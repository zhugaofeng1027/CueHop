"""Case-local Stage 3 interventions on the live inference path."""

from functools import partial
import re

import numpy as np

from agent.evidence_experiments import _initial_items, _items
from agent.time_anchor import TimeAnchor
from common import config
from common.utils import topk_answers_by_similarity


MODES = {
    "v3_a_compact": (True, False, False),
    "v3_b_gate": (False, True, False),
    "v3_ab": (True, True, False),
    "v3_abc": (True, True, True),
}
MARGIN, COVERAGE = .03, .50
STOPWORDS = frozenset("a about after all also am an and any are as at be been before being but by can could did do "
                      "does doing for from had has have he her here him his how i if in into is it its me my no nor not "
                      "of on once only or other our ours out over same she should so some than that the their them "
                      "then there these they this those through to too under up very was we were what when where "
                      "which while who whom why will with would you your s t m re ve ll d".split())
TOKENS = re.compile(r"[^\W\d_]+")
ROW_ID = re.compile(r"^(?:Time:[^\n]+?\s+)?(D\d+:\d+)(-\d+)?:")
TURN_ID = re.compile(r"D\d+:\d+")


def terms(text):
    return set(TOKENS.findall(text.casefold())) - STOPWORDS


def route_features(question, vector, ids, texts, vectors):
    """BGE cosine ranks distinct turns; coverage uses the same top five evidence rows."""
    if len(ids) < 5 or not (len(ids) == len(texts) == len(vectors)):
        return None
    try:
        q, mat = np.asarray(vector).reshape(-1), np.vstack(vectors)
        norms = np.linalg.norm(mat, axis=1)
        if (q.size != mat.shape[1] or not np.isfinite(q).all() or np.linalg.norm(q) <= 0
                or not np.isfinite(norms).all() or np.any(norms <= 0)):
            return None
        ranked, scores, _, rows = topk_answers_by_similarity(
            q / np.linalg.norm(q), mat / norms[:, None], ids, k=config.K2, answer_texts=texts)
        query_terms = terms(question)
        if len(ranked) < 5 or not query_terms:
            return None
        # Ignore ID/time headers as well as speaker labels; lexical coverage is evidence text.
        seen = set()
        for row in rows[:5]:
            header = ROW_ID.match(row)
            body = row[header.end():] if header else row
            speaker, sep, content = body.partition(":")
            if sep and 0 < len(speaker.split()) <= 4 and all(c.isalpha() or c in " .-'_" for c in speaker):
                body = content
            seen.update(terms(body))
        return ranked, rows, float(scores[0] - scores[4]), len(query_terms & seen) / len(query_terms)
    except (TypeError, ValueError):
        return None


class LateStop:
    """Observe newly delivered graph turns, not ID mentions in tool arguments or prose."""

    def __init__(self, graph, payload, trace):
        self.graph, self.trace = graph, trace
        self.seen = self.ids(_initial_items(payload))
        self.steps = 0
        self.stagnant = []

    def ids(self, rows):
        ids = set()
        for row in rows:
            if not isinstance(row, str) or not (m := ROW_ID.match(row.strip())):
                continue
            raw, suffix = m.groups()
            event = self.graph.episode_events.get(raw + (suffix or ""))
            if event is not None:
                ids.update(TURN_ID.findall(event.origin))
            elif raw in self.graph.raw_text.get(raw.split(":", 1)[0], {}):
                ids.add(raw)
        return ids

    def __call__(self, round_id, results):
        self.steps += 1
        delivered = self.ids(row for result in results for row in _items(result.get("content")))
        if delivered - self.seen:
            self.seen.update(delivered)
            self.stagnant.clear()
            return False
        self.stagnant.append(round_id)
        if self.steps < 4 or len(self.stagnant) < 2:
            return False
        self.trace.row["interventions"].append(dict(kind="v3_late_stop", round=round_id, step=self.steps,
            seen_turns=len(self.seen), stagnant_rounds=self.stagnant[-2:], reason="two_batches_without_new_turns"))
        return True


class Stage3Policy:
    def __init__(self, mode, question, graph, encode, trace, *, strict_gate_coverage=False):
        anchor, self.gate, self.late_stop = MODES[mode]
        self.anchor = TimeAnchor(graph, compact=True) if anchor else None
        self.question, self.encode, self.trace = question, encode, trace
        self.gates = []
        self.strict_gate_coverage = strict_gate_coverage

    def rank(self, path, agent, vector, keys, ids, texts, vectors):
        if not self.gate:
            return None
        decision = dict(kind="v3_gate", route="original", path=path, reason="missing_features",
                        top1_minus_top5_margin=None, non_stopword_coverage=None, skipped_fine=0, skipped_tag=0)
        self.gates.append(decision)
        self.trace.row["interventions"].append(decision)
        features = route_features(self.question, vector, ids, texts, vectors)
        if features is None:
            return None
        ranked, selected, margin, coverage = features
        decision.update(top1_minus_top5_margin=margin, non_stopword_coverage=coverage, reason="below_threshold")
        coverage_ok = coverage > COVERAGE if self.strict_gate_coverage else coverage >= COVERAGE
        if not (margin >= MARGIN and coverage_ok):
            return None

        # Validate local tag features before committing to the route. Only the
        # first-answer tag scorer is replaced; the tool bridge retains its rankers.
        tags = {item["id"]: agent.memory.get_tag_list(item["id"]) for item in keys["keywords"]}
        unique = list(dict.fromkeys(t for values in tags.values() if len(values) > config.TAG_MAX for t in values))
        tag_scores = {}
        if unique:
            try:
                mat = np.asarray(self.encode(unique, "context"))
                q = np.asarray(vector).reshape(-1)
                norms = np.linalg.norm(mat, axis=1)
                if mat.shape != (len(unique), q.size) or not np.isfinite(norms).all() or np.any(norms <= 0):
                    raise ValueError("Invalid tag vectors")
                values = np.clip((mat @ q) / (norms * np.linalg.norm(q)), 0, 1)
                tag_scores = dict(zip(unique, map(float, values)))
            except (ValueError, TypeError, RuntimeError):
                decision.update(reason="missing_tag_features")
                return None

        decision.update(route="local", reason="margin_and_coverage", skipped_fine=int(len(ids) > config.K2))

        def tag_scorer(_key, values):
            scores = {tag: tag_scores[tag] for tag in values}
            decision["skipped_tag"] += 1
            return scores

        return ranked, selected, tag_scorer

    def prepare(self, agent, payload):
        options = {}
        if self.gate and not self.gates:
            self.trace.row["interventions"].append(dict(kind="v3_gate", route="original", path="no_coarse_pool",
                reason="missing_features", top1_minus_top5_margin=None, non_stopword_coverage=None,
                skipped_fine=0, skipped_tag=0))
        if self.anchor:
            payload = self.anchor.initial(payload)
            options["execute_tool"] = partial(agent.tool_bridge.call, transform_output=self.anchor.tool_output)
        if self.late_stop:
            options["stop_after_tools"] = LateStop(agent.memory, payload, self.trace)
        return payload, options
