"""Experiment A: annotate existing evidence from the saved graph only."""

import ast
import json
import re
from collections import defaultdict
from datetime import date, datetime


MODE = "v2a_time_anchor"
_ROW = re.compile(r"^(?:Time:[^\n]+?\s+)?(?P<id>D\d+:(?:\d+(?:-\d+)?|t\d+)):")
_TAG = re.compile(r"^(key:.*?,tag:.*?:)(\[.*\])$", re.DOTALL)
_EVIDENCE_TOOLS = {"edges_by_tag", "query_event_context", "query_personal_aspect", "query_topic_events"}


def _metadata(value):
    if isinstance(value, str) and value.strip().casefold() not in {"", "none", "null", "unknown", "n/a"}:
        return value.strip()
    return None


class TimeAnchor:
    def __init__(self, graph, *, compact=False):
        self.graph = graph
        self.compact = compact
        self._session_times = None

    def session_time(self, session):
        if self._session_times is None:
            times = defaultdict(set)
            for event in self.graph.episode_events.values():
                if (stamp := _metadata(event.conversation_time)) is not None:
                    times[event.origin.split(":", 1)[0]].add(stamp)
            self._session_times = {sid: next(iter(values)) for sid, values in times.items() if len(values) == 1}
        return self._session_times.get(session)

    def row(self, text):
        if not isinstance(text, str) or not (match := _ROW.match(text)):
            return text
        eid = match["id"]
        event = self.graph.episode_events.get(eid)
        origin = event.origin if event is not None else eid
        session = origin.split(":", 1)[0]
        raw = self.graph.raw_text.get(session, {}).get(origin)
        is_topic = eid in self.graph.topic_dict
        if event is None and raw is None and not is_topic:
            return text

        conversation_time = (_metadata(event.conversation_time) if event is not None else None)
        if conversation_time is None:
            conversation_time = self.session_time(session)
        fields = {"conversation_time": conversation_time}
        # Only use the exact rewritten event, not a raw turn or topic. Do not
        # duplicate Time: or present the rewrite's conversation-date default
        # as an independent event-time anchor.
        if event is not None and "-" in eid and (self.compact or not text.startswith("Time:")):
            event_time = _metadata(event.time)
            if event_time and conversation_time and event_time != conversation_time:
                try:
                    if date.fromisoformat(event_time).isoformat() == event_time:
                        fields["event_time"] = event_time
                except ValueError:
                    pass
        if self.compact:
            stamp = self.day(conversation_time)
            if stamp is None:
                return text
            event_day = fields.get("event_time")
            suffix = f"|evt:{event_day}" if event_day and event_day != stamp else ""
            return text[:match.end()] + f"[{stamp}{suffix}] " + text[match.end():]
        if raw and ":" in raw:
            fields["speaker"] = _metadata(raw.split(":", 1)[0])
        fields = {key: value for key, value in fields.items() if value is not None}
        if not fields:
            return text
        header, body = text[:match.end()], text[match.end():]
        return header + "[graph metadata: " + json.dumps(fields, ensure_ascii=False) + "] " + body

    @staticmethod
    def day(stamp):
        if not stamp:
            return None
        try:
            return datetime.fromisoformat(stamp).date().isoformat()
        except ValueError:
            for layout in ("%I:%M %p on %d %B, %Y", "%Y/%m/%d (%a) %H:%M", "%Y/%m/%d"):
                try:
                    return datetime.strptime(stamp, layout).date().isoformat()
                except ValueError:
                    pass
        return None

    def tag_group(self, text):
        if isinstance(text, str) and (match := _TAG.match(text)):
            try:
                rows = ast.literal_eval(match[2])
            except (ValueError, SyntaxError, RecursionError):
                return text
            if isinstance(rows, list):
                changed = [self.row(row) for row in rows]
                if changed != rows:
                    return match[1] + repr(changed)
            return text
        return self.row(text)

    def initial(self, payload):
        result = dict(payload)
        for key in ("key_sentences", "similar_sentence", "key_tag_sentences", "similar_topic"):
            if isinstance(rows := payload.get(key), list):
                annotate = self.tag_group if key == "key_tag_sentences" else self.row
                result[key] = [annotate(row) for row in rows]
        return result

    def tool_output(self, name, output):
        if name not in _EVIDENCE_TOOLS:
            return output
        if isinstance(output, list):
            return [self.row(row) for row in output]
        if isinstance(output, str):
            # Context and topic tools return JSON arrays rather than Python lists.
            try:
                rows = json.loads(output)
            except ValueError:
                return output
            if isinstance(rows, list):
                changed = [self.row(row) for row in rows]
                if changed != rows:
                    return json.dumps(changed, ensure_ascii=False)
        return output
