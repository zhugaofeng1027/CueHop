"""M_view: chronological, de-duplicated first-round evidence view.

Only changes the payload presented to the first answer call; it never edits
the original Answer Prompt or adds model calls.
"""

import ast
import re

from agent.time_anchor import _ROW, _TAG, TimeAnchor


class ChronoView:
    NOTE = ("[Evidence View] Entries below are ordered chronologically from earliest to latest. "
            "When a user's situation, preference, plan, or count changes over time, later dates "
            "reflect the more recent state.")

    def __init__(self, graph, trace, anchor=None):
        self.graph, self.trace, self.anchor = graph, trace, anchor

    @staticmethod
    def _day(stamp):
        if not stamp:
            return None
        day = TimeAnchor.day(stamp)
        if day:
            return day
        match = re.search(r"(\d{4}-\d{2}-\d{2})", str(stamp))
        return match.group(1) if match else str(stamp)

    def _event_meta(self, eid):
        event = self.graph.episode_events.get(eid)
        origin = event.origin if event is not None else eid
        session = origin.split(":", 1)[0]
        conversation = self._day(event.conversation_time if event is not None else None)
        event_time = self._day(event.time if event is not None else None)
        return event, origin, session, conversation or "9999-99-99", event_time or "9999-99-99"

    @staticmethod
    def _natural_id(text):
        parts = re.findall(r"\d+|[^\d]+", text or "")
        return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)

    def _sort_key(self, row):
        match = _ROW.match(row) if isinstance(row, str) else None
        if not match:
            return ("9999-99-99", "9999-99-99", (2, ""), (2, ""), str(row))
        eid = match["id"]
        _, origin, session, conversation, event_time = self._event_meta(eid)
        turn, _, variant = origin.partition(":")
        return (conversation, event_time, self._natural_id(session), self._natural_id(turn),
                self._natural_id(variant), str(row))

    def _row_identity(self, row):
        match = _ROW.match(row) if isinstance(row, str) else None
        if not match:
            return (str(row),)
        eid = match["id"]
        _, origin, _, _, _ = self._event_meta(eid)
        return (origin, match.end(), row[match.end():])

    def _dedup_sort(self, rows, seen):
        unique = []
        local = set()
        for row in rows:
            identity = self._row_identity(row)
            if identity in seen or identity in local:
                continue
            local.add(identity)
            unique.append(row)
        unique.sort(key=self._sort_key)
        seen.update(local)
        return unique

    def _neighbor_user(self, row, pool):
        match = _ROW.match(row) if isinstance(row, str) else None
        if not match:
            return None
        eid = match["id"]
        event, origin, session, _, _ = self._event_meta(eid)
        turns = self.graph.raw_text.get(session, {})
        raw = turns.get(origin)
        if not raw or not raw.casefold().startswith("assistant:"):
            return None
        try:
            number = int(origin.split(":", 1)[1])
        except (IndexError, ValueError):
            return None
        previous = None
        for tid in turns:
            try:
                candidate = int(tid.split(":", 1)[1])
            except (IndexError, ValueError):
                continue
            if candidate < number and (previous is None or candidate > previous[0]):
                previous = (candidate, tid)
        if previous is None or previous[1] in pool:
            return None
        content = turns[previous[1]]
        if not content.casefold().startswith("user:"):
            return None
        if len(content) > 300:
            content = content[:300]
        row = f"{previous[1]}:{content}"
        return self.anchor.row(row) if self.anchor is not None else row

    def _complete(self, rows, pool, budget):
        output = []
        for row in rows:
            if budget[0] > 0:
                neighbor = self._neighbor_user(row, pool)
                if neighbor is not None:
                    pool.add(_ROW.match(neighbor)["id"] if _ROW.match(neighbor) else neighbor)
                    output.append(neighbor)
                    budget[0] -= 1
                    self.trace.row["interventions"].append(dict(kind="v5_chrono_neighbor",
                                                                 neighbor=str(neighbor)[:120]))
            output.append(row)
        return output

    def initial(self, payload):
        if not isinstance(payload, dict):
            return payload
        result = dict(payload)
        seen, pool, budget = set(), set(), [4]
        key_rows = [row for row in (payload.get("key_sentences") or []) if isinstance(row, str)]
        anchor_rows = self._dedup_sort(key_rows, seen)
        for row in anchor_rows:
            match = _ROW.match(row)
            if match:
                _, origin, _, _, _ = self._event_meta(match["id"])
                pool.add(origin)
                pool.add(match["id"])
        neighbor_count_before = budget[0]
        anchor_rows = self._complete(anchor_rows, pool, budget)
        anchor_rows.sort(key=self._sort_key)

        tag_groups = []
        for raw in payload.get("key_tag_sentences") or []:
            if not isinstance(raw, str):
                tag_groups.append(raw)
                continue
            match = _TAG.match(raw)
            if not match:
                tag_groups.append(raw)
                continue
            try:
                inner = ast.literal_eval(match[2])
            except (ValueError, SyntaxError, RecursionError):
                tag_groups.append(raw)
                continue
            if not isinstance(inner, list):
                tag_groups.append(raw)
                continue
            inner_rows = self._dedup_sort([row for row in inner if isinstance(row, str)], seen)
            for row in inner_rows:
                header = _ROW.match(row)
                if header:
                    _, origin, _, _, _ = self._event_meta(header["id"])
                    pool.add(origin)
                    pool.add(header["id"])
            inner_rows = self._complete(inner_rows, pool, budget)
            inner_rows.sort(key=self._sort_key)
            tag_groups.append((min((self._sort_key(row) for row in inner_rows), default=("9999",) * 5),
                               match[1] + repr(inner_rows)))
        tag_groups.sort(key=lambda item: item[0] if isinstance(item, tuple) else ("9999-99-99",) * 5)
        result["key_tag_sentences"] = [item[1] if isinstance(item, tuple) else item for item in tag_groups]

        dates = set()
        for row in anchor_rows:
            match = _ROW.match(row)
            if match:
                _, _, session, conversation, _ = self._event_meta(match["id"])
                dates.add(conversation if conversation != "9999-99-99" else session)
        if len(dates) >= 2 and anchor_rows:
            anchor_rows.insert(0, self.NOTE)
        result["key_sentences"] = anchor_rows
        self.trace.row["interventions"].append(dict(
            kind="v5_chrono_view", rows=len(anchor_rows), dates=len(dates),
            neighbors=neighbor_count_before - budget[0]))
        return result
