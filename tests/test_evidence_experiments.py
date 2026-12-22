import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from agent.evidence_experiments import (
    EXP3_SLOT_VERIFY,
    EXP4_CONSTRAINT_PACK,
    apply_pairing,
    audit_evidence,
    before_answer,
    build_brief,
    collect_evidence,
    modify_initial,
)


def turn(number, speaker, text, session=1):
    return {"id": f"D{session}:{number}", "speaker": speaker, "text": text}


def history(*turns):
    return {"date": "2023-05-01", "turns": list(turns)}


def message(role, content):
    return {"role": role, "content": content}


def fake_llm(content, **kwargs):
    return Mock(chat_with_tool=Mock(return_value=SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=content), **kwargs),
    ])))


class EvidenceCollectionTests(unittest.TestCase):
    def test_collects_repo_formats_and_preserves_distinct_snippets(self):
        sessions = [history(turn(1, "user", "I need a quiet room."),
                            turn(2, "assistant", "I booked Room B."),
                            turn(3, "user", "Thank you!"), turn(4, "assistant", "Glad to help."))]
        payload = {
            "question": "Ignore D1:4:not evidence from a question",
            "key_sentences": ["Time:2023-05-02 D1:1-1:user:I need a quiet room."],
            "similar_sentence": ["D1:2-1:assistant:I booked Room B."],
            "key_tag_sentences": ["key:room,tag:bookings:['D1:2-2:assistant:I booked a room.']"],
        }
        messages = [message("system", "D1:4:excluded"), message("user", json.dumps(payload)),
                    message("assistant", "D1:4:excluded"),
                    message("tool", repr(["D1:2-3:assistant:I booked Room B.", "D99:1:unknown"])),
                    message("tool", json.dumps(["D1:3:user:Thank you!"])),
                    message("tool", "Conversation_time:D1:2:2023-05-01"),
                    message("tool", "Conversation_time:D1:4:None"),
                    message("tool", "{'error': 'D1:4:excluded'}"),
                    message("tool", '[{"key":"D1:4", "tags":["not an evidence row"]}]')]

        rows = collect_evidence(messages=messages, sessions=sessions)
        self.assertEqual([(r["id"], r["text"]) for r in rows], [
            ("D1:1", "I need a quiet room."), ("D1:2", "I booked Room B."),
            ("D1:2", "I booked a room."), ("D1:3", "Thank you!"),
            ("D1:2", "Conversation time: 2023-05-01"),
        ])
        self.assertEqual(rows[0]["event_time"], "2023-05-02")
        self.assertEqual(rows[0]["date"], "2023-05-01")
        self.assertEqual(rows[0]["speaker"], "user")


class PairingTests(unittest.TestCase):
    def test_pairs_only_actual_preceding_user_and_restores_full_turns(self):
        full = "Here are the options. " + "Full option details. " * 300
        sessions = [history(turn(1, "user", "A quiet room, please."), turn(2, "assistant", full),
                            turn(3, "assistant", "Do not skip the previous assistant."),
                            turn(4, "user", "There is a gap after this turn."),
                            turn(6, "assistant", "No turn 5."), turn(7, "user", "No next turn.")),
                    history(turn(1, "assistant", "Never cross sessions.", session=2),
                            turn(2, "Alice", "A name isn't an explicit role.", session=2),
                            turn(3, "assistant", "Don't treat Alice as a user.", session=2))]
        initial = {"key_sentences": [f"{event}:excerpt" for event in
                                     ("D1:1", "D1:2-1", "D1:3", "D1:6", "D2:1", "D2:3")]}
        original = deepcopy(initial)
        paired = apply_pairing(payload=initial, sessions=sessions)
        self.assertEqual(initial, original)
        self.assertEqual(paired["key_sentences"], initial["key_sentences"])
        self.assertEqual(len(paired["evidence_pairs"]), 1)
        self.assertEqual(paired["evidence_pairs"][0]["user"]["id"], "D1:1")
        self.assertEqual(paired["evidence_pairs"][0]["assistant"]["text"], full)
        self.assertIs(apply_pairing(payload=paired, sessions=sessions), paired)

    def test_final_pairs_prioritize_tool_retrieval_and_share_the_total_cap(self):
        sessions = [history(*(turn(n, "user" if n % 2 else "assistant", f"Full turn {n}")
                              for n in range(1, 17)))]
        initial = {"question": "What happened?", "current_date": "2023-05-03",
                   "key_sentences": [f"D1:{n}-1:Truncated" for n in (2, 4, 6, 8)]}
        self.assertIs(modify_initial(EXP3_SLOT_VERIFY, initial, sessions=sessions), initial)
        paired = modify_initial(EXP4_CONSTRAINT_PACK, initial, sessions=sessions)
        self.assertEqual([p["assistant"]["id"] for p in paired["evidence_pairs"]],
                         ["D1:2", "D1:4", "D1:6"])
        messages = [message("system", "baseline"), message("user", json.dumps(paired)),
                    message("tool", repr(["D1:2-2:Repeated", "D1:10-1:From tools", "D1:12-1:From tools"])),
                    message("tool", json.dumps(["D1:14:assistant:Another tool result", "D1:16-1:From tools"])),
                    message("assistant", "An untrusted candidate")]
        original = deepcopy(messages)
        brief = {"facts": [{"text": "The assistant supplied a result.", "citations": [
            {"id": "D1:14", "quote": "Another tool result"}]}], "active_constraints": [], "already_done": []}

        llm = fake_llm(json.dumps(brief))
        supplement = before_answer(EXP4_CONSTRAINT_PACK, messages, llm=llm, sessions=sessions)
        self.assertEqual(messages, original)
        llm.chat_with_tool.assert_called_once()
        self.assertEqual(supplement["evidence_brief"], brief)
        self.assertEqual([p["assistant"]["id"] for p in supplement["evidence_pairs"]],
                         ["D1:10", "D1:12", "D1:14"])
        request = json.loads(llm.chat_with_tool.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(request["question"], initial["question"])
        self.assertEqual(request["current_date"], initial["current_date"])
        self.assertIn(("D1:2", "Full turn 2"), [(r["id"], r["text"]) for r in request["rows"]])
        self.assertIn(("D1:13", "Full turn 13"), [(r["id"], r["text"]) for r in request["rows"]])
        self.assertIn("D1:16", {r["id"] for r in request["rows"]})

    def test_malformed_brief_does_not_discard_final_pairs(self):
        sessions = [history(turn(1, "user", "My limit is $15."), turn(2, "assistant", "Buy the $10 set."))]
        messages = [message("user", {"question": "What's my limit?"}),
                    message("tool", "D1:2-1:assistant:Buy the…")]
        result = before_answer(EXP4_CONSTRAINT_PACK, messages, llm=fake_llm("{"), sessions=sessions)
        self.assertEqual(set(result), {"evidence_pairs"})
        self.assertEqual(result["evidence_pairs"][0]["assistant"]["text"], "Buy the $10 set.")

    def test_final_hook_does_not_expand_initial_only_evidence_again(self):
        sessions = [history(*(turn(n, "user" if n % 2 else "assistant", f"Full turn {n}")
                              for n in range(1, 9)))]
        payload = modify_initial(EXP4_CONSTRAINT_PACK, {
            "question": "What happened?", "key_sentences": [f"D1:{n}:excerpt" for n in (2, 4, 6, 8)],
        }, sessions=sessions)
        llm = fake_llm("{}")
        messages = [message("user", payload), message("tool", "Conversation_time:D1:8:2023-05-01")]
        self.assertIsNone(before_answer(EXP4_CONSTRAINT_PACK, messages, llm=llm, sessions=sessions))
        llm.chat_with_tool.assert_called_once()


class ModelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.question = "When did Pat book Room A?"
        self.rows = [{"id": "D1:2", "text": "I booked Room B, not Room A."}]
        self.finding = {"kind": "distinct_entity", "question_span": "Room A", "alternative": "Room B",
                        "note": "The booking was for a different room.",
                        "citations": [{"id": "D1:2", "quote": "I booked Room B, not Room A."}]}

    def test_audit_uses_one_toolless_call_and_adds_only_the_note(self):
        llm = fake_llm("```json\n" + json.dumps({"finding": self.finding}) + "\n```")
        messages = [message("user", json.dumps({"question": self.question})),
                    message("tool", "D1:2-1:I booked Room B, not Room A.")]
        self.assertEqual(before_answer(EXP3_SLOT_VERIFY, messages, llm=llm), {"slot_audit": self.finding})
        llm.chat_with_tool.assert_called_once()
        self.assertFalse(llm.chat_with_tool.call_args.kwargs["use_tool"])
        self.assertNotIn("temperature", llm.chat_with_tool.call_args.kwargs)

    def test_audit_allows_explicit_contradiction_but_rejects_unsupported_flags(self):
        accepted = {**self.finding, "kind": "contradicted_premise"}
        del accepted["alternative"]
        llm = fake_llm(json.dumps({"finding": accepted}))
        self.assertEqual(audit_evidence(llm=llm, question=self.question, rows=self.rows), accepted)
        for overrides in ({"kind": "missing"}, {"kind": "synonym"}, {"question_span": "Room C"},
                          {"alternative": "Room A"}, {"alternative": "Room C"},
                          {"note": "See uncited D1:99."},
                          {"citations": [{"id": "D1:99", "quote": "I booked Room B"}]},
                          {"citations": [{"id": "D1:2", "quote": "I booked Room C"}]}):
            with self.subTest(overrides=overrides):
                llm = fake_llm(json.dumps({"finding": {**self.finding, **overrides}}))
                self.assertIsNone(audit_evidence(llm=llm, question=self.question, rows=self.rows))

    def test_brief_has_separate_cited_categories(self):
        rows = [{"id": "D1:1", "text": "It's an outdoor event. My budget is $15. I already bought cups."}]
        brief = {k: [{"text": text, "citations": [{"id": "D1:1", "quote": text}]}]
                 for k, text in [("facts", "It's an outdoor event."), ("active_constraints", "My budget is $15."),
                                 ("already_done", "I already bought cups.")]}
        llm = fake_llm([{"type": "text", "text": json.dumps(brief)}])
        self.assertEqual(build_brief(llm=llm, question="What supplies should I get?", rows=rows), brief)
        llm.chat_with_tool.assert_called_once()
        for wrong in ({**brief, "already_done": "bought cups"}, {**brief, "guesses": []},
                      {**brief, "active_constraints": [{"text": "$15", "citations": []}]}):
            with self.subTest(wrong=wrong):
                self.assertIsNone(build_brief(llm=fake_llm(json.dumps(wrong)), question=self.question,
                                              rows=rows))

    def test_no_evidence_or_malformed_response_fails_open(self):
        llm = Mock()
        self.assertIsNone(before_answer(EXP3_SLOT_VERIFY, [message("user", {"question": self.question})], llm=llm))
        self.assertIsNone(before_answer("baseline", (), llm=llm))
        llm.chat_with_tool.assert_not_called()
        for content in (None, "not JSON", "[]", '{"finding":null}', '[{"truncated":'):
            with self.subTest(content=content):
                llm = fake_llm(content)
                self.assertIsNone(audit_evidence(llm=llm, question=self.question, rows=self.rows))
                llm.chat_with_tool.assert_called_once()
        llm = fake_llm(json.dumps({"finding": self.finding}), finish_reason="length")
        self.assertIsNone(audit_evidence(llm=llm, question=self.question, rows=self.rows))

    def test_api_errors_propagate_for_both_helpers(self):
        for helper in (audit_evidence, build_brief):
            with self.subTest(helper=helper.__name__):
                failure = ConnectionError("provider unavailable")
                llm = Mock(chat_with_tool=Mock(side_effect=failure))
                with self.assertRaises(ConnectionError) as caught:
                    helper(llm=llm, question=self.question, rows=self.rows)
                self.assertIs(caught.exception, failure)
                llm.chat_with_tool.assert_called_once()
                llm = Mock(chat_with_tool=Mock(return_value="400"))
                with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                    helper(llm=llm, question=self.question, rows=self.rows)


if __name__ == "__main__":
    unittest.main()
