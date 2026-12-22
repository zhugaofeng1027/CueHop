"""Case-local Stage 4 interventions layered on v3_ab."""

import json
import re
from functools import partial

from agent.stage3 import Stage3Policy
from agent.time_anchor import _EVIDENCE_TOOLS, _ROW
from common import config
from prompts.prompts import Prompts


class MechanicalCalls:
    def __init__(self, trace):
        self.trace = trace

    def install(self, llm):
        legacy = llm.chat_text

        def compact(*, messages, **options):
            system = messages[0]["content"]
            if system == Prompts.QUESTION_KEY_SYSTEM_PROMPT:
                kind, payload = "keywords", messages[1]["content"]
                prompt = ('Extract at most 12 key entity, action, object, topic or time phrases verbatim. '
                          'Give up to three short synonyms or inflections per key. JSON only: '
                          '{"keywords":[["key","variant"]],"question_time":""}. '
                          'Set question_time only for stated calendar ranges: YYYY-MM-DD, YYYY-MM-DD '
                          'or MM-DD, MM-DD if year absent. Repeat single dates; never infer a year.')
            elif system in (Prompts.ANSWER_SORT_PROMPT, Prompts.ANSWER_SORT_PROMPT2):
                kind, payload = "events", json.loads(messages[1]["content"])
                rows = payload.pop("similar_sentence")
                identifiers = [(_ROW.match(row)["id"] if _ROW.match(row) else None) for row in rows]
                payload["candidates"] = rows
                prompt = ('Select useful evidence, best first, including distinct facts needed to answer. '
                          f'Return up to {config.K2} 1-based candidate positions. JSON only: {{"ids":[1,3]}}.')
            elif system == Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT:
                kind, payload = "tags", json.loads(messages[1]["content"])
                prompt = ('Rank useful tags for the question/event and keyword. Return 1-based positions, '
                          f'best first, at most {config.TAG_LIMIT} in total. Put directly useful tags in strong '
                          'and other useful tags in weak. JSON only: {"strong":[2],"weak":[4]}.')
            else:
                return legacy(messages=messages, **options)

            call_index = len(self.trace.row["calls"])
            response = llm.chat_with_tool(messages=[{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], use_tool=False,
                extra_body={"thinking": {"type": "disabled"}}, response_format={"type": "json_object"},
                max_tokens=512 if kind == "keywords" else 160, **options)
            self.trace.row["calls"][call_index]["mechanical_kind"] = (
                "rank" if kind == "events" else "question_key" if kind == "keywords" else
                "tag_sort_tool" if self.trace.row["rounds"] else "tag_sort_pre")
            try:
                data = json.loads(response.choices[0].message.content)
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                if kind == "keywords":
                    pairs = data["keywords"]
                    keys = [{"id": p[0], "alternatives": p[1:4]} for p in pairs[:12]
                            if isinstance(p, list) and p and all(isinstance(x, str) and x.strip() for x in p)]
                    stamp = data.get("question_time") or ""
                    return dict(keywords=keys, question_time=stamp if re.fullmatch(
                        r"(?:\d{4}-)?\d{2}-\d{2},\s*(?:\d{4}-)?\d{2}-\d{2}", str(stamp)) else "")
                if kind == "events":
                    ids = list(dict.fromkeys(identifiers[i] for i in indices(data["ids"], len(rows))
                                             if identifiers[i]))[:config.K2]
                    return dict(events=ids, relevance_scores={key: 1 for key in ids})
                tags = payload["tags"]
                scores = {tags[i]: .5 for i in indices(data.get("weak", []), len(tags))}
                scores = {**{tags[i]: 1 for i in indices(data.get("strong", []), len(tags))}, **{
                    k: v for k, v in scores.items() if k not in {tags[i] for i in indices(data.get("strong", []), len(tags))}}}
                return {"tag_scores": scores}
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                self.trace.row["interventions"].append(dict(kind="v4_mechanical_fallback", call=call_index))
                return legacy(messages=messages, **options)

        llm.chat_text = compact


def indices(values, length):
    if not isinstance(values, list):
        raise ValueError("Expected a position list")
    return [i - 1 for i in dict.fromkeys(i for i in values if type(i) is int and 1 <= i <= length)]


class TurnDedup:
    """Only replace exact repeated evidence bodies, never a new rewrite of a turn."""

    def __init__(self, graph, trace):
        self.graph, self.trace = graph, trace
        self.seen = set()
        self.pending = set()
        self.round = -1

    def __call__(self, name, value):
        if name not in _EVIDENCE_TOOLS:
            return value
        encoded = isinstance(value, str)
        try:
            rows = json.loads(value) if encoded else value
        except ValueError:
            return value
        if not isinstance(rows, list):
            return value
        round_id = len(self.trace.row["rounds"])
        if round_id != self.round:
            self.seen.update(self.pending)
            self.pending.clear()
            self.round = round_id
        result = []
        for row in rows:
            match = _ROW.match(row) if isinstance(row, str) else None
            if match is None or not re.fullmatch(r"D\d+:\d+(?:-\d+)?", eid := match["id"]):
                result.append(row)
                continue
            event = self.graph.episode_events.get(eid)
            origin = event.origin if event is not None else eid
            key = (origin, row[match.end():])
            if key in self.seen:
                result.append(f"[already shown: {origin}]")
                self.trace.row["interventions"].append(dict(kind="v4_turn_reference", id=origin, round=round_id))
            else:
                self.pending.add(key)
                result.append(row)
        if result == rows:
            return value
        return json.dumps(result, ensure_ascii=False) if encoded else result


class Stage4Policy(Stage3Policy):
    def __init__(self, question, graph, encode, trace, *, route1=False, dedup=False, route2=False):
        super().__init__("v3_ab", question, graph, encode, trace)
        self.mechanical = MechanicalCalls(trace) if route1 else None
        self.dedup = TurnDedup(graph, trace) if dedup else None
        from agent.stage4_index import LocalIndexPolicy

        self.index = LocalIndexPolicy(graph, question, trace) if route2 else None

    def prepare(self, agent, payload):
        payload, options = super().prepare(agent, payload)
        if self.dedup:
            def transform(name, value):
                return self.dedup(name, self.anchor.tool_output(name, value))

            options["execute_tool"] = partial(agent.tool_bridge.call, transform_output=transform)
        if self.index:
            return self.index.prepare(payload, self.anchor, options)
        return payload, options
