"""Local, question-only routing and evidence selection on saved memory."""

import math
import re
from collections import Counter

from agent.stage3 import STOPWORDS
from agent.time_anchor import _ROW


FACT = re.compile(r"^(?:who|what|which|where|when|how (?:many|much|old|long|often)|did|does|do|was|were|is|are|has|have)\b", re.I)
AGGREGATE = re.compile(r"\b(?:how many|how much|how long|how often|total|which|in common|save|both|order|all|instead of|compared (?:with|to)|difference)\b", re.I)
FOCUS = re.compile(r"\b(?:instead of|rather than|compared (?:with|to)|versus|vs\.?|and)\b", re.I)
NOUN_PHRASE = re.compile(r"\b(?:my|his|her|their|our|the)\s+([\w'-]+)(?=\s*(?:[?.!,;'’]|$))", re.I)
PROPER = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
IGNORE = STOPWORDS | frozenset("name person people job time year day month week months years days birthday party work thing place friend friends family event fact information currently current last first recent most more better best different earlier later today yesterday tomorrow january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday".split())


def tokens(text):
    def singular(word):
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 3 and word.endswith(("ches", "shes", "sses", "xes", "zzes")):
            return word[:-2]
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word

    return tuple(map(singular, re.findall(r"[a-z0-9]+", text.casefold())))


def scan_targets(question):
    # A single standalone question: dialogue prefixes and continuation turns are not fact queries.
    if not FACT.match(question) or not question.endswith("?") or question.count("?") != 1 or "\n" in question:
        return []
    quoted = re.findall(r'[“"]([^”"]{2,60})[”"]', question)
    proper = [m[0] for m in PROPER.finditer(question) if m.start() > 0]
    object_spans = NOUN_PHRASE.findall(question)
    object_spans += re.findall(r"\b(?:play|collect|own|buy|bought|adopted)\s+(?:an?\s+)?([a-z]+(?:\s+[a-z]+)?)(?=\s+(?:with|at|in|on|for|have|did|do)\b|[?.,]|$)", question, re.I)
    object_spans += re.findall(r"\bhow many\s+([a-z]+(?:\s+[a-z]+)?)(?=\s+(?:have|did|do|were|are)\b)", question, re.I) if not re.search(r"\bor\b", question, re.I) else []
    if re.search(r"\b(?:both|in common)\b", question, re.I):
        proper = []  # Named subjects can be implicit speaker labels, not literal body targets.
    targets = []
    for raw in quoted + proper + object_spans:
        parts = raw.casefold().split()
        norm = tokens(raw)
        if norm and len(norm) <= 4 and all(p not in IGNORE for p in parts) and len(raw) >= 3:
            if norm not in {tokens(t) for t in targets}:
                targets.append(raw)
    return targets[:5]


def local_rows(graph):
    for sid, turns in sorted(graph.raw_text.items()):
        for tid, content in sorted(turns.items()):
            _, sep, text = content.partition(":")
            yield sid, tid, content, tokens(text if sep else content)


def hits(rows, target):
    term = tokens(target)
    return sum(words[i:i + len(term)] == term for _, _, _, words in rows
               for i, word in enumerate(words) if word == term[0])


def focus_queries(question):
    if not re.search(r"\b(?:both|in common|instead of|rather than|compar\w+|versus|difference)\b", question, re.I):
        return ()
    parts = FOCUS.split(question, maxsplit=1)
    return tuple(parts) if len(parts) == 2 and all(set(tokens(p)) - IGNORE for p in parts) else ()


def balanced(question, rows, k=8):
    queries = (question, *focus_queries(question))
    terms = [set(tokens(query)) - IGNORE for query in queries]
    candidate_sets = [set(row[3]) for row in rows]
    freq = Counter(term for words in candidate_sets for term in words)
    weight = {t: math.log1p(len(rows) / (1 + freq[t])) for ts in terms for t in ts}
    rankings = []
    for ts in terms:
        ranked = [(sum(weight[t] for t in sorted(ts & words)), row) for row, words in zip(rows, candidate_sets)]
        rankings.append([row for score, row in sorted(ranked, key=lambda x: (-x[0], x[1][1])) if score > 0])
    selected, seen, sessions = [], set(), Counter()

    def add(row):
        sid, tid, *_ = row
        if tid not in seen and sessions[sid] < k // 2:
            selected.append(row)
            seen.add(tid)
            sessions[sid] += 1
            return True
        return False

    for ix in (0, *range(1, len(rankings))):
        for row in rankings[ix]:
            if add(row):
                break
    for row in rankings[0]:
        if len(selected) == k:
            break
        add(row)
    return selected


def merge_evidence(legacy, added, graph):
    """Keep first-pass priority but enforce a session cap on the merged turn pool."""
    budget = max(len(legacy), len(added))
    cap = max(1, (budget + 1) // 2)
    seen, sessions, result = set(), Counter(), []
    candidates = legacy[:2] + added[:3] + legacy[2:] + added[3:]
    for row in candidates:
        if len(result) == budget:
            break
        header = _ROW.match(row) if isinstance(row, str) else None
        if header:
            eid = header["id"]
            event = graph.episode_events.get(eid)
            origin = event.origin if event is not None else eid
            sid = origin.split(":", 1)[0]
            if origin in seen or sessions[sid] >= cap:
                continue
            seen.add(origin)
            sessions[sid] += 1
        result.append(row)
    return result


class LocalIndexPolicy:
    def __init__(self, graph, question, trace):
        self.graph, self.question, self.trace = graph, question.strip(), trace

    def prepare(self, payload, anchor, options):
        q = self.question
        targets = scan_targets(q)
        aggregate = bool(FACT.match(q) and q.endswith("?") and AGGREGATE.search(q))
        rows = list(local_rows(self.graph)) if targets or aggregate else []
        counts = {target: hits(rows, target) for target in targets}
        # A single missing subordinate term is not enough to throttle a supported question.
        missing = bool(counts) and not any(counts.values())
        self.trace.row["interventions"].append(dict(kind="v4_index_check", targets=counts, triggered=missing,
                                                    max_steps=1 if missing else None))
        if missing:
            target = next(iter(counts))
            note = (f'[Memory Index Check] Exact term "{target}" does not appear in any stored session; '
                    'retrieved turns below may refer to related/different entities. Verify carefully before answering.')
            payload = dict(memory_index_check=note, **payload)
            options["stop_after_tools"] = lambda _round, _results: True
        if aggregate:
            selected = balanced(q, rows)
            if selected:
                added = [anchor.row(f"{tid}:{text}") for _, tid, text, _ in selected]
                legacy = payload.get("key_sentences", [])
                if len({row[0] for row in selected}) > 1:
                    payload["key_sentences"] = merge_evidence(legacy, added, self.graph)
                self.trace.row["interventions"].append(dict(kind="v4_session_balance",
                    focus_queries=list(focus_queries(q)), ids=[row[1] for row in selected],
                    applied=len({row[0] for row in selected}) > 1))
        return payload, options
