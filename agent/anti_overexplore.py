"""Stage 2 C: case-local evidence compaction and a lexical stall gate."""

import ast
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone

from agent.evidence_experiments import _initial_items, _items, _manifest


MODE = "v2c_anti_overexplore"
_ID = r"D\d+:\d+"
_HEADER = re.compile(rf"^(?:Time:(?P<time>[^\n]*?)\s+)?(?P<event>{_ID}(?:-\d+)?):\s*(?=\S)")
_TIME_REPLY = re.compile(rf"^Conversation_time:(?P<event>{_ID}(?:-\d+)?):(?P<time>.+)$")
_FIELDS = ("key_sentences", "similar_sentence", "key_tag_sentences", "retrieved", "evidence_pairs")
_EVIDENCE_TOOLS = {"edges_by_tag", "query_event_context", "query_personal_aspect", "query_topic_events"}
_EXPLORATION_NOTE = "Answer using the evidence collected so far. The search was not exhaustive."
_STOPWORDS = set("about after again also and are before can could did does during each for from had has have "
                 "how into was were what when where which who why will with would you your their they them "
                 "that this the she her his him some more much many tell please give should been being "
                 "extra explanations reasons original text".split())
_MULTIHOP = re.compile(
    r"\b(?:and|or|both|between|compare|compared|versus|in common|how (?:many|much|long|often|old)|"
    r"first|last|earliest|latest|previous|before|after|since|until|changed|total|all|every|"
    r"according to|(?:that|which|who) \w+ (?:had|has|have|was|did|\w+ed))\b", re.I)
_ATTRIBUTE = r"(?P<attribute>name|title|colou?r|brand|model|breed|size)"
_SINGLE_SLOT = tuple(re.compile(pattern, re.I) for pattern in (
    rf"what (?:is|was) the {_ATTRIBUTE} of (?P<target>.+)\?",
    rf"what (?:is|was) (?P<target>.+)['’]s {_ATTRIBUTE}\?",
    rf"what {_ATTRIBUTE} (?:is|was) (?P<target>.+)\?",
))


def _timestamp(value):
    value = " ".join(value.split())
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(timezone.utc).replace(tzinfo=None) if parsed.tzinfo else parsed
    except ValueError:
        pass
    for fmt in ("%I:%M %p on %d %B, %Y", "%Y/%m/%d (%a) %H:%M", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return datetime.max


def _words(text):
    return set(re.findall(r"[^\W\d_]+", text.casefold()))


def _question_text(question):
    # Strip baseline formatting instructions, not actual dialogue or question content.
    return re.split(r" After identifying the corresponding event,| No extra explanations", question)[0].strip()


def _targets(question):
    question = re.sub(r"^Current date: [^.]+\. Continue this dialogue naturally as [^.]+\.\s*", "", question)
    return {word for word in _words(question) - _STOPWORDS if len(word) >= 3}


def _single_slot(question):
    """Only trust explicit single-attribute questions with a concrete surface anchor."""
    for pattern in _SINGLE_SLOT:
        if match := pattern.fullmatch(question):
            target = match["target"].strip()
            noun = re.sub(r"^(?:my|your|his|her|our|their|the) ", "", target, flags=re.I)
            quoted = target[:1] in {'"', "'", "“", "‘"} and target[-1:] in {'"', "'", "”", "’"}
            if quoted:
                noun = target[1:-1]
            elif noun == target and (not noun or not noun[0].isupper()):
                return set(), set()
            terms = _words(noun)
            if (not re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+){0,3}", noun)
                    or not any(len(word) >= 3 for word in terms - _STOPWORDS)
                    or terms & {"one", "thing", "stuff", "something", "that", "which", "who",
                                "from", "with", "for", "of", "in", "on", "to"}):
                return set(), set()
            attribute = match["attribute"].casefold()
            return terms - _STOPWORDS, {"color", "colour"} if attribute in {"color", "colour"} else {attribute}
    return set(), set()


def _overlaps(terms, text):
    if not terms:
        return False
    words = _words(text)
    # Treat simple plurals as possible matches, not as proof of a fact.
    return bool(terms & words or any(word + "s" in words or (word.endswith("s") and word[:-1] in words)
                                    for word in terms))


def _result_items(content):
    # ToolBridge stringifies dictionaries (including errors) with Python repr.
    if isinstance(content, str) and content.lstrip().startswith("{"):
        try:
            value = ast.literal_eval(content.strip())
            if isinstance(value, dict):
                yield value
                return
        except (ValueError, SyntaxError, RecursionError):
            pass
    yield from _items(content)


class AntiOverexplore:
    """Create once per case; pass the instance as ``LLM.chat_with_tools_once(after_tools=...)``.

    ``sessions`` is the dated dialogue manifest. Optional ``episode_events`` maps
    graph event IDs to objects with an ``origin`` field. Only retrieved IDs are
    hydrated from the manifest; there is no additional retrieval or model call.
    ``matches_target`` optionally overrides the default question-word overlap
    check with a callable taking a canonical turn row and opts out of the lexical
    absence gate. A case-local instance is not reusable.
    """

    def __init__(self, *, sessions, episode_events=None, trace=None, patience=2, matches_target=None):
        if patience < 2:
            raise ValueError("Stage 2 C requires at least two consecutive stalled batches")
        self.turns, _ = _manifest(sessions)
        self._dates = {date: _timestamp(date) for date in {r.get("date", "") for r in self.turns.values()}}
        self.episodes = episode_events if episode_events is not None else {}
        self.trace = trace
        self.patience = patience
        self.matches_target = matches_target
        self.initial = None
        self.seen = set()
        self.streak = 0
        self.absence_streak = 0
        self.has_attribute_hint = False
        self.has_match = False
        self.queries = []
        self._query_keys = set()
        self._other_initial = {}
        self._event_times = {}
        self._conversation_times = {}
        self._last_round = None
        self._navigation_state = {}

    def _ids(self, item):
        if isinstance(item, str):
            match = _HEADER.match(item.strip())
            event_id = match["event"] if match else None
            event_time = match["time"] if match else None
        else:
            event_id = item.get("id") if isinstance(item, Mapping) and item.get("text") else None
            event_time = item.get("event_time") if event_id else None
        if not isinstance(event_id, str) or not re.fullmatch(rf"{_ID}(?:-\d+)?", event_id):
            return set()
        origin = getattr(self.episodes.get(event_id), "origin", None) if "-" in event_id else None
        ids = re.findall(_ID, str(origin)) or [event_id.split("-")[0]]
        known = self.turns.keys() & ids
        if isinstance(event_time, str) and event_time.strip().casefold() not in {"", "none", "null", "unknown"}:
            for turn_id in known:
                self._event_times.setdefault(turn_id, {}).setdefault(event_time.strip(), None)
        return known

    def _matching(self, ids):
        if self.matches_target is not None:
            return {i for i in ids if self.matches_target(dict(self.turns[i]))}
        return {i for i in ids if _overlaps(self.targets, self.turns[i]["text"])}

    @staticmethod
    def _snippet(item):
        if isinstance(item, str) and (match := _HEADER.match(item.strip())):
            return item.strip()[match.end():]
        if isinstance(item, Mapping) and isinstance(item.get("text"), str):
            return item["text"]
        return ""

    def _order(self, turn_id):
        session, number = map(int, turn_id[1:].split(":"))
        return self._dates[self.turns[turn_id].get("date", "")], session, number

    def __call__(self, round_id, messages, calls, results):
        user_index = next(i for i, m in enumerate(messages) if m["role"] == "user")
        if self.initial is None:
            self.initial = json.loads(messages[user_index]["content"])
            question = _question_text(self.initial.get("question", ""))
            self.complex_question = bool(_MULTIHOP.search(question)) or "\n" in question or question.count("?") > 1
            anchor, self.attributes = _single_slot(question) if not self.complex_question else (set(), set())
            self.absence_eligible = bool(anchor) and self.matches_target is None
            self.targets = anchor if self.absence_eligible else _targets(question)
            initial_match = False
            for field in _FIELDS:
                for item in _initial_items({field: self.initial.get(field)}):
                    if ids := self._ids(item):
                        self.seen.update(ids)
                    else:
                        self._other_initial.setdefault(field, []).append(item)
                    if self.absence_eligible:
                        snippet = self._snippet(item)
                        initial_match |= _overlaps(self.targets, snippet)
                        self.has_attribute_hint |= _overlaps(self.attributes, snippet)
            self.has_match = initial_match or bool(self._matching(self.seen))
            self.has_attribute_hint |= any(_overlaps(self.attributes, self.turns[i]["text"]) for i in self.seen)

        additions = set()
        latest = []
        latest_queries = set()
        failed_batch = False
        evidence_search = False
        unreadable_evidence = False
        matched_snippets = set()
        unlinked_target_hint = False
        for call, result in zip(calls, results):
            function = call.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}")
            except (ValueError, TypeError):
                args = {}
            args = args if isinstance(args, dict) else {}
            query = {"tool": function.get("name"), "args": {k: v for k, v in args.items() if k != "note"}}
            key = json.dumps(query, ensure_ascii=False, sort_keys=True)
            latest_queries.add(key)
            if key not in self._query_keys:
                self._query_keys.add(key)
                self.queries.append(query)

            content = result.get("content")
            is_evidence_search = query["tool"] in _EVIDENCE_TOOLS
            evidence_search |= is_evidence_search
            residual, found = [], set()
            for item in _result_items(content):
                if isinstance(item, str) and (anchor := _TIME_REPLY.fullmatch(item.strip())):
                    stamp = anchor["time"].strip()
                    if stamp.casefold() not in {"", "none", "null", "unknown"}:
                        for turn_id in self._ids(f"{anchor['event']}:timestamp"):
                            self._conversation_times.setdefault(turn_id, {}).setdefault(stamp, None)
                    residual.append(item)
                    continue  # Time metadata must not count as a newly retrieved turn.
                ids = self._ids(item) if is_evidence_search else set()
                if ids:
                    found.update(ids)
                else:
                    residual.append(item)
                    failed_batch |= isinstance(item, Mapping) and "error" in item
                if self.absence_eligible and is_evidence_search:
                    snippet = self._snippet(item)
                    if _overlaps(self.targets, snippet):
                        matched_snippets.update(ids)
                        unlinked_target_hint |= not ids
                    self.has_attribute_hint |= _overlaps(self.attributes, snippet)
            if is_evidence_search:
                empty = content.strip() == "[]" if isinstance(content, str) else content in ([], ())
                unreadable_evidence |= bool(residual) or (not found and not empty)
            additions.update(found)
            if (query["tool"] in {"query_event_keywords", "query_personal_information"}
                    and not any(isinstance(item, Mapping) and "error" in item for item in residual)):
                if residual:
                    self._navigation_state[key] = {**query, "results": residual}
                else:
                    self._navigation_state.pop(key, None)
            if found:
                content = json.dumps({"turn_ids": sorted(found, key=self._order),
                                      **({"other_results": residual} if residual else {})}, ensure_ascii=False)
            latest.append({**result, "content": content})

        new_ids = additions - self.seen
        matches = self._matching(new_ids) | (matched_snippets & new_ids)
        first_match = not self.has_match and bool(matched_snippets or matches or unlinked_target_hint)
        self.seen.update(additions)
        self.has_match = self.has_match or first_match
        if self._last_round != round_id - 1:
            self.streak = 0
            self.absence_streak = 0
        self._last_round = round_id
        usable_batch = evidence_search and not (failed_batch or unreadable_evidence)
        self.streak = 0 if not usable_batch or matches or first_match else self.streak + 1
        # An absence stop needs actual fresh, readable distractors, not repeated
        # lookups, empty results, keyword lists, or timestamps alone.
        self.has_attribute_hint |= any(_overlaps(self.attributes, self.turns[i]["text"]) for i in additions)
        negative_batch = (self.absence_eligible and not self.has_match and not self.has_attribute_hint
                          and usable_batch and bool(new_ids))
        self.absence_streak = self.absence_streak + 1 if negative_batch else 0
        reason = None
        if self.absence_streak >= self.patience:
            reason = "target_not_seen_after_unrelated_turns"
        elif not self.complex_question and self.has_match and self.streak >= self.patience:
            reason = "consecutive_rounds_without_new_target_turns"
        stop = reason is not None

        # Keep navigation metadata and the question; replace recognized evidence
        # with one chronological board under the original primary evidence key.
        payload = {key: value for key, value in self.initial.items() if key not in _FIELDS}
        primary = "similar_sentence" if "similar_sentence" in self.initial else "key_sentences"
        board = []
        for turn_id in sorted(self.seen, key=self._order):
            row = self.turns[turn_id]
            meta = f"[Session time: {row['date']}] " if row.get("date") else ""
            if times := self._event_times.get(turn_id):
                meta += f"[Retrieved event time: {', '.join(times)}] "
            if times := self._conversation_times.get(turn_id):
                meta += f"[Queried conversation time: {', '.join(times)}] "
            board.append(f"{turn_id}:{meta}{row['speaker']}:{row['text']}")
        if self._other_initial:
            payload["other_initial_evidence"] = self._other_initial
        payload[primary] = board
        payload["tool_queries"] = self.queries
        if stop:
            payload["exploration_note"] = _EXPLORATION_NOTE
        # Carry the latest successful lookup for each navigation query so a
        # keyword/person lookup can still be used after another tool batch.
        if states := [state for key, state in self._navigation_state.items() if key not in latest_queries]:
            payload["tool_state"] = states
        user = {**messages[user_index], "content": json.dumps(payload, ensure_ascii=False)}
        compact = [*messages[:user_index], user, messages[-len(results) - 1], *latest]
        if self.trace is not None:
            self.trace.row["interventions"].append(dict(
                exp_mode=MODE, round=round_id, board_size=len(board),
                new_turn_ids=sorted(new_ids, key=self._order),
                new_target_turn_ids=sorted(matches, key=self._order),
                stalled_rounds=self.streak, absence_stalled_rounds=self.absence_streak,
                absence_eligible=self.absence_eligible, target_seen=self.has_match,
                attribute_hint=self.has_attribute_hint, multihop_guard=self.complex_question,
                evidence_search=evidence_search, unreadable_evidence=unreadable_evidence,
                failed_batch=failed_batch, early_stop=stop, reason=reason,
                query_count=len(self.queries),
            ))
        return compact, stop
