"""v5A policies: question-only routing, compact ranking, and incremental evidence."""

import json
import math
import re
from functools import partial
from threading import Lock
from time import perf_counter

from agent.chrono_view import ChronoView
from agent.evidence_experiments import _initial_items
from agent.hybrid_entry import HybridEntry
from agent.stage3 import Stage3Policy
from agent.stage4 import TurnDedup
from agent.stage4_index import hits, local_rows, scan_targets
from agent.time_anchor import _EVIDENCE_TOOLS, _ROW
from common import config
from prompts.prompts import Prompts


EXEMPTIONS = {
    "aggregate": re.compile(r"\b(?:how (?:many|much|long|often)|total(?:ed|led)?|both|all|each|every|which|in common|"
                            r"sav(?:e|ed|es|ing)|order(?:ed|s|ing)?|combined|cumulative|sum|count(?:ed|s|ing)?)\b", re.I),
    "compare": re.compile(r"\b(?:compar(?:e[ds]?|ing|ison)|different|differences?|versus|vs\.?|rather than|"
                          r"instead of|more than|less than|similarities)\b", re.I),
    "update": re.compile(r"\b(?:latest|current(?:ly)?|still|no longer|used to|chang(?:e[ds]?|ing)|"
                         r"updat(?:e[ds]?|ing)|now|most recent|ended up|previously|initially|originally)\b", re.I),
    "multihop": re.compile(r"\b(?:before and after|across (?:different|multiple)|over (?:the years|time)|"
                           r"first.{1,80}\b(?:then|last)|(?:who|where|what)\b[^?]{0,100}"
                           r"\band (?:who|where|what|when|why|how)|what (?:led|prompted|caused)\b)", re.I),
}

KEY_PROMPT = Prompts.QUESTION_KEY_SYSTEM_PROMPT + (
    "\nReturn one compact JSON object, no Markdown or prose. Do not cap the number of keywords or alternatives; "
    "fully expand synonyms and inflections. If the question states a current date or any calendar date/range "
    "(including a leading 'Current date: YYYY-MM-DD.' or a date inside the question), you must copy it into "
    "question_time in the required range format; never omit a stated date or year."
)
EVENT_PROMPT = (
    "Select useful candidate events, best first, with recall as the priority. Keep every plausibly useful event "
    "within the limit, including indirect evidence, time and sequence context, distinct facts for a count or "
    "aggregate, and implicit emotion or preference cues. Do not discard complementary evidence merely because "
    "an event seems to answer the question on its own. Return only compact JSON with up to "
    f'{config.K2} 1-based positions: {{"ids":[1,3]}}.'
)
TAG_PROMPT = (
    "Rank useful tags for the question/event and keyword. Return 1-based positions, best first, at most "
    f'{config.TAG_LIMIT} tags total. Strong tags directly support retrieval; weak tags may help. '
    'Return only compact JSON: {"strong":[2],"weak":[4]}.'
)


def rank_values(values, identifiers):
    """Accept 1-based integer positions and exact string IDs, including IDs with colons.

    Out-of-range or hallucinated items are discarded when at least one valid
    item remains; only a list with no usable item raises.
    """
    if not isinstance(values, list):
        raise ValueError("Expected a rank list")
    allowed = set(identifiers) - {None}
    result = []
    for value in values:
        if type(value) is int and 1 <= value <= len(identifiers):
            value = identifiers[value - 1]
        if isinstance(value, str) and value not in allowed:
            parts = value.rsplit(":", 1)
            if len(parts) > 1 and parts[1] and not parts[1][0].isdigit():
                value = parts[0]
        if isinstance(value, str) and value in allowed:
            result.append(value)
    if values and not result:
        raise ValueError("No valid candidate ID or position")
    return list(dict.fromkeys(result))


def event_ids(rows):
    alternate = re.compile(r"^(?P<id>[\w.-]+:\d+(?:-\d+)?):")
    return [match["id"] if (match := _ROW.match(row) or alternate.match(row)) else None for row in rows]


def keywords(data):
    rows = data["keywords"]
    stamp = data.get("question_time", "") or ""
    if not isinstance(rows, list) or not isinstance(stamp, str) or (stamp and not re.fullmatch(
            r"(?:\d{4}-\d{2}-\d{2},\s*\d{4}-\d{2}-\d{2}|\d{2}-\d{2},\s*\d{2}-\d{2})", stamp)):
        raise ValueError("Invalid keywords or question_time")
    parsed = []
    for row in rows:
        if isinstance(row, list) and row:
            row = {"id": row[0], "alternatives": row[1:]}
        key, variants = row["id"], row["alternatives"]
        if (not isinstance(key, str) or not key.strip() or not isinstance(variants, list)
                or not all(isinstance(v, str) and v.strip() for v in variants)):
            raise ValueError("Invalid keyword entry")
        parsed.append({"id": key, "alternatives": variants})
    return dict(keywords=parsed, question_time=stamp)


class MechanicalCalls:
    def __init__(self, trace):
        self.trace = trace

    def install(self, llm):
        legacy = llm.chat_text

        def compact(*, messages, **options):
            system, user = messages[0]["content"], messages[1]["content"]
            if system == Prompts.QUESTION_KEY_SYSTEM_PROMPT:
                kind, prompt, payload = "question_key", KEY_PROMPT, user
            elif system in (Prompts.ANSWER_SORT_PROMPT, Prompts.ANSWER_SORT_PROMPT2):
                kind, prompt = "rank", EVENT_PROMPT
                obj = json.loads(user)
                candidates = obj["candidates"] = obj.pop("similar_sentence")
                payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            elif system == Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT:
                kind = "tag_sort_tool" if self.trace.row["rounds"] else "tag_sort_pre"
                prompt, payload = TAG_PROMPT, user
            else:
                return legacy(messages=messages, **options)

            request = options | {
                "extra_body": {"thinking": {"type": "disabled"}},
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "max_tokens": 1536 if kind == "question_key" else 1024,
            }
            response = None
            index = None
            out = None
            reason = "parse_or_contract"
            for attempt in range(2):
                index = len(self.trace.row["calls"])
                response = llm.chat_with_tool(messages=[{"role": "system", "content": prompt},
                    {"role": "user", "content": payload}], use_tool=False, **request)
                self.trace.row["calls"][index]["mechanical_kind"] = kind
                reason = "parse_or_contract"
                try:
                    choice = response.choices[0]
                    if getattr(choice.message, "reasoning_content", None) and not choice.message.content:
                        reason = "reasoning_leak"
                    if choice.finish_reason == "length":
                        reason = "length"
                        raise ValueError("Truncated compact call")
                    data = json.loads(choice.message.content)
                    if not isinstance(data, dict):
                        raise ValueError("Expected a JSON object")
                    if kind == "question_key":
                        out = keywords(data)
                    elif kind == "rank":
                        ids = rank_values(data["ids"], event_ids(candidates))[:config.K2]
                        if not ids:
                            raise ValueError("No selected events")
                        out = dict(events=ids, relevance_scores=dict.fromkeys(ids, 1))
                    else:
                        tags = json.loads(user)["tags"]
                        strong = rank_values(data.get("strong", []), tags)
                        weak = rank_values(data.get("weak", []), tags)
                        ranked = list(dict.fromkeys(strong + weak))[:config.TAG_LIMIT]
                        out = {"tag_scores": {tag: 1 if tag in strong else .5 for tag in ranked}}
                    break
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    out = None
                    if attempt == 0 and reason in ("length", "reasoning_leak"):
                        continue
                    break
            if out is None:
                self.trace.row["interventions"].append(dict(kind="v5_mechanical_fallback", call=index,
                                                            bucket=kind, reason=reason))
                out = legacy(messages=messages, **options)
            if kind == "question_key" and isinstance(out, dict):
                self.trace.row["v5_keywords"] = dict(count=len(out.get("keywords") or []),
                                                     question_time=out.get("question_time") or "")
            return out

        llm.chat_text = compact


class BGEEventRanker:
    """One process-local CPU cross-encoder, at most one scoring job at a time."""

    def __init__(self, path, *, threads=2, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(path / "model.safetensors")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch, self.batch_size, self.lock = torch, batch_size, Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).to("cpu").eval()

    def select(self, question, ids, rows, trace):
        if len(ids) != len(rows):
            raise ValueError("BGE candidates are not aligned")
        wait = compute = 0.0
        indices = list(range(len(rows)))
        if len(rows) > 15:
            bodies = [row[match.end():].lstrip() if (match := _ROW.match(row)) else
                      (row.removeprefix(eid + ":").lstrip() if eid else row) for eid, row in zip(ids, rows)]
            started = perf_counter()
            with self.lock:
                entered = perf_counter()
                wait = entered - started
                scores = []
                with self.torch.inference_mode():
                    for i in range(0, len(bodies), self.batch_size):
                        batch = bodies[i:i + self.batch_size]
                        inputs = self.tokenizer([question] * len(batch), batch, padding=True,
                                                truncation=True, max_length=512, return_tensors="pt")
                        scores.extend(self.model(**inputs).logits.reshape(-1).tolist())
                compute = perf_counter() - entered
            if len(scores) != len(rows) or not all(map(math.isfinite, scores)):
                raise ValueError("BGE returned invalid candidate scores")
            indices = sorted(indices, key=lambda i: (-scores[i], i))[:15]
        trace.row["interventions"].append(dict(kind="v5_bge_event", wait_sec=wait, compute_sec=compute,
                                                candidates=len(rows), selected=len(indices)))
        return [ids[i] for i in indices], [rows[i] for i in indices], None


class IncrementalTools(TurnDedup):
    """Preserve v4 tool-to-tool references; count fresh bodies against initial and tool evidence."""

    def __init__(self, graph, trace, payload, *, dedup, early_stop):
        super().__init__(graph, trace)
        self.dedup, self.early_stop = dedup, early_stop
        self.delivered = self.keys(_initial_items(payload))
        self.batch = set()
        self.batch_tools = []
        self.meta_seen = set()
        self.batch_meta_new = False

    def keys(self, rows):
        keys = set()
        for row in rows:
            if not isinstance(row, str) or not (match := _ROW.match(row)):
                continue
            eid = match["id"]
            if not re.fullmatch(r"D\d+:\d+(?:-\d+)?", eid):
                continue
            event = self.graph.episode_events.get(eid)
            body = row[match.end():]
            if body.strip():
                keys.add((event.origin if event is not None else eid, body))
        return keys

    def __call__(self, name, value):
        self.batch_tools.append(name)
        if name in _EVIDENCE_TOOLS:
            try:
                rows = json.loads(value) if isinstance(value, str) else value
            except ValueError:
                rows = None
            if isinstance(rows, list):
                self.batch.update(self.keys(rows))
        else:
            token = (name, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False,
                                                                           sort_keys=True, default=str))
            if token not in self.meta_seen:
                self.meta_seen.add(token)
                self.batch_meta_new = True
        return super().__call__(name, value) if self.dedup else value

    def stop(self, round_id, _results):
        new = self.batch - self.delivered
        self.delivered.update(self.batch)
        self.batch.clear()
        tools, self.batch_tools = self.batch_tools, []
        meta_new, self.batch_meta_new = self.batch_meta_new, False
        self.trace.row["interventions"].append(dict(kind="v5_tool_batch", step=round_id, new_turns=len(new),
                                                    tools=tools, new_meta=meta_new))
        all_evidence = bool(tools) and all(name in _EVIDENCE_TOOLS for name in tools)
        all_duplicate_meta = bool(tools) and all(name not in _EVIDENCE_TOOLS for name in tools) and not meta_new
        if self.early_stop and not new and (all_evidence or all_duplicate_meta):
            self.trace.row["interventions"].append(dict(kind="v5_zero_new_stop", step=round_id, new_turns=0))
            note = ("[Search State] This step returned 0 new unseen evidence turns. Stop exploring and "
                    "provide your final answer based on the collected evidence.")
            for result in (_results or [])[-1:]:
                if isinstance(result, dict) and isinstance(result.get("content"), str):
                    result["content"] = result["content"] + "\n" + note
            return True
        return False


class Stage5Policy(Stage3Policy):
    def __init__(self, question, graph, encode, trace, *, b_exemption=True, compact_calls=True,
                 bge=None, bge_question=None, dedup=True, early_stop=True, zero_hit_guard_v2=False,
                 hybrid_entry=False, hybrid_config=None, fix_tool_query_drift=False, chrono_view=False,
                 strict_gate_coverage=False):
        super().__init__("v3_ab", question, graph, encode, trace,
                         strict_gate_coverage=strict_gate_coverage)
        self.graph, self.bge, self.bge_question = graph, bge, bge_question or question
        self.mechanical = MechanicalCalls(trace) if compact_calls else None
        self.dedup, self.early_stop, self.guard = dedup, early_stop, zero_hit_guard_v2
        self.hybrid = HybridEntry(graph, **(hybrid_config or {})) if hybrid_entry else None
        self.fix_tool_query_drift = fix_tool_query_drift
        self.view = ChronoView(graph, trace, self.anchor) if chrono_view else None
        matches = [name for name, pattern in EXEMPTIONS.items() if pattern.search(question)] if b_exemption else []
        self.exemption = dict(kind="v5_b_exemption", rules=matches, applied=False) if matches else None
        if self.exemption:
            trace.row["interventions"].append(self.exemption)

    def hybrid_entry(self, question_emb, query_answers, question_keys=None, allowed_origins=None):
        if self.hybrid is None:
            return None
        result = self.hybrid.candidates(question_emb, query_answers, question_keys, allowed_origins)
        if result is not None:
            self.trace.row["interventions"].append(dict(
                kind="v5_hybrid_entry", selected=len(result[0]),
                weights=dict(lex=self.hybrid.w_lex, dense=self.hybrid.w_dense,
                             ppr=self.hybrid.w_ppr if self.hybrid.enable_ppr else 0.0)))
        return result

    def rank(self, path, agent, vector, keys, ids, texts, vectors):
        local = super().rank(path, agent, vector, keys, ids, texts, vectors)
        if self.exemption:
            self.exemption["applied"] |= local is not None
            if self.gates:
                self.gates[-1].update(route="original", reason="v5_question_exemption", skipped_fine=0, skipped_tag=0)
        elif local is not None:
            return local
        if self.bge is not None:
            return self.bge.select(self.bge_question, ids, texts, self.trace)
        return None

    def rank_temporal_evidence(self, rows):
        if self.bge is None:
            return rows
        return self.bge.select(self.bge_question, event_ids(rows), rows, self.trace)[1]

    def prepare(self, agent, payload):
        controller = getattr(agent, "memory_controller", None)
        if controller is not None:
            controller.fix_tool_query_drift = self.fix_tool_query_drift
            if self.fix_tool_query_drift:
                controller.current_question = self.question
        payload, options = super().prepare(agent, payload)
        if self.view is not None:
            payload = self.view.initial(payload)
        incremental = IncrementalTools(self.graph, self.trace, payload, dedup=self.dedup,
                                       early_stop=self.early_stop) if self.dedup or self.early_stop else None
        if incremental:
            def transform(name, value):
                return incremental(name, self.anchor.tool_output(name, value))

            options["execute_tool"] = partial(agent.tool_bridge.call, transform_output=transform)
            options["stop_after_tools"] = incremental.stop
        if self.guard:
            targets = scan_targets(self.question.strip())
            rows = list(local_rows(self.graph)) if targets else []
            counts = {target: hits(rows, target) for target in targets}
            missing = bool(counts) and not any(counts.values())
            self.trace.row["interventions"].append(dict(kind="v5_zero_hit_guard", targets=counts,
                                                        triggered=missing, max_steps=1 if missing else None))
            if missing:
                target = next(iter(counts))
                note = (f'[Memory Index Check] Exact term "{target}" has 0 occurrences across all stored conversation '
                        'sessions. Retrieved turns below may mention related or different entities. Verify carefully '
                        f'during at most 1 follow-up check for synonyms/paraphrases. If "{target}" is genuinely not '
                        'mentioned: (1) do NOT assume a count of 0 or infer frequencies/attributes from a different '
                        'entity; (2) state concisely that the information was not mentioned / is not enough to '
                        'determine, without extrapolating unverified extra details from other turns.')
                payload = dict(memory_index_check=note, **payload)

                def stop(round_id, results):
                    if incremental:
                        incremental.stop(round_id, results)
                    return True

                options["stop_after_tools"] = stop
        return payload, options
