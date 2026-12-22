import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from agent.anti_overexplore import MODE, AntiOverexplore
from benchmarks.inference_trace import InferenceTrace
from llm.controller import LLM
from prompts.prompts import Prompts


def session(date, *rows):
    return {"date": date, "turns": [{"id": i, "speaker": "user", "text": text} for i, text in rows]}


def call(number, tool="edges_by_tag", **args):
    return {"id": str(number), "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}


def reply(tool, content):
    return {"role": "tool", "tool_call_id": tool["id"], "content": content}


def assistant(*tools):
    return {"role": "assistant", "content": None, "tool_calls": list(tools)}


def completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        model_dump=lambda: message, content=message.get("content")))])


def payload(messages):
    return json.loads(next(m["content"] for m in messages if m["role"] == "user"))


class AntiOverexploreTests(unittest.TestCase):
    def setUp(self):
        self.sessions = [session("9:10 pm on 3 March, 2023", ("D1:1", "I bought a kayak."),
                                 ("D1:2", "The kayak was blue.")),
                         session("2023/03/03 (Fri) 07:20", ("D2:1", "I went hiking."),
                                 ("D2:2", "I rented a kayak.")),
                         session("2023-04-02", ("D3:1", "A quiet afternoon."))]
        self.start = [{"role": "system", "content": "Frozen prompt with exact spacing. "},
                      {"role": "user", "content": json.dumps({
                          "question": "Where did I get my kayak?",
                          "key_sentences": ["Time:2023-02-01 D1:1-1:I bought a kayak."],
                          "key_tag_sentences": ["key:kayak,tag:purchase:['D1:1-2:I bought a kayak.']"],
                          "keys_candidates": [{"key": "kayak"}],
                          "similar_topic": ["D1:t1:Activities"], "current_date": "2023-04-02",
                      }, indent=2)}]
        self.trace = InferenceTrace(dict(id="case", dataset="synthetic", category=2, question="kayak?"), MODE)

    @staticmethod
    def batch(policy, number, previous, *pairs):
        calls, results = zip(*[(c, reply(c, out)) for c, out in pairs])
        return policy(number, [*previous, assistant(*calls), *results], calls, results)

    def test_board_deduplicates_origins_orders_session_time_and_keeps_latest_tool_state(self):
        graph = {"D1:3-4": SimpleNamespace(origin="D1:2, D2:2")}
        policy = AntiOverexplore(sessions=self.sessions, episode_events=graph, trace=self.trace)
        time_query = call(3, "query_conversation_time", event_id="D1:1-1")
        messages, stop = self.batch(policy, 1, self.start,
            (call(1, tag="purchase"), "['D1:3-4:extra details', 'D2:1:mentions D3:1']"),
            (call(2, "query_event_keywords", event_id="D1:1"), '[{"key":"paddles"}]'),
            (time_query, "Conversation_time:D1:1-1:2023-03-03"))
        self.assertFalse(stop)
        self.assertEqual(messages[0], self.start[0])
        self.assertEqual([m["tool_call_id"] for m in messages[3:]], ["1", "2", "3"])
        self.assertEqual(json.loads(messages[3]["content"])["turn_ids"], ["D2:1", "D2:2", "D1:2"])
        self.assertEqual(messages[-1]["content"], "Conversation_time:D1:1-1:2023-03-03")
        start_before = deepcopy(self.start)

        messages, stop = self.batch(policy, 2, messages,
            (call(4, tag="purchase", note="different note"), '["D1:1-3:duplicate"]'))
        self.assertFalse(stop)
        self.assertEqual(self.start, start_before)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool"])
        self.assertEqual(messages[-1]["tool_call_id"], "4")
        data = payload(messages)
        self.assertEqual([row.split(":", 2)[:2] for row in data["key_sentences"]],
                         [["D2", "1"], ["D2", "2"], ["D1", "1"], ["D1", "2"]])
        self.assertIn("Retrieved event time: 2023-02-01", data["key_sentences"][2])
        self.assertIn("Queried conversation time: 2023-03-03", data["key_sentences"][2])
        self.assertNotIn("key_tag_sentences", data)
        self.assertEqual(data["similar_topic"], payload(self.start)["similar_topic"])
        self.assertEqual(data["current_date"], "2023-04-02")
        self.assertEqual(len(data["tool_queries"]), 3)
        self.assertEqual(data["tool_state"][0]["results"], [{"key": "paddles"}])
        self.assertEqual(self.trace.row["interventions"][0]["new_target_turn_ids"], ["D2:2", "D1:2"])

    def test_stop_needs_two_successful_stalls_and_at_least_one_matching_turn(self):
        policy = AntiOverexplore(sessions=self.sessions, trace=self.trace)
        messages = self.start
        for number, content, expected in (
            (1, "[]", False),
            (2, "['D2:2:I rented a kayak.']", False),  # progress resets the first stall
            (3, "['D3:1:Unrelated']", False),        # new ID but no target match
            (4, "{'error':'lookup failed'}", False),  # failure cannot establish a stall
            (5, "[]", False),
            (6, "[]", True),
        ):
            messages, stop = self.batch(policy, number, messages, (call(number), content))
            self.assertEqual(stop, expected, f"round {number}")
        events = self.trace.row["interventions"]
        self.assertEqual([e["stalled_rounds"] for e in events], [1, 0, 1, 0, 1, 2])
        self.assertEqual(events[-1]["reason"], "consecutive_rounds_without_new_target_turns")

        # A fresh case does not inherit either the board or the evidence-dependent stop.
        fresh = AntiOverexplore(sessions=self.sessions)
        messages = [{"role": "user", "content": '{"question":"Where is the violin?"}'}]
        for number in (1, 2, 3):
            messages, stop = self.batch(fresh, number, messages, (call(number), "[]"))
            self.assertFalse(stop)
        self.assertEqual(payload(messages)["key_sentences"], [])

    def test_frozen_replay_early_stop_changes_only_tool_choice_not_prompt(self):
        llm = LLM.__new__(LLM)  # No API client.
        llm.trace = self.trace
        first, second = call(1), call(2)
        requests = []
        model_replies = iter([assistant(first), assistant(second), {
            "role": "assistant", "content": '{"mode":"answer","answer":"at the store","supports":["D1:1"]}',
        }])

        def chat(**kwargs):
            requests.append(deepcopy(kwargs))
            return completion(next(model_replies))

        llm.chat_with_tool = chat
        execute = Mock(side_effect=lambda batch: [reply(c, "[]") for c in batch])
        frozen = deepcopy(self.start)
        answer = llm.chat_with_tools_once(first_messages=frozen, tools=[{"type": "function"}], model="frozen-model",
            execute_tool=execute, max_rounds=4, category=2,
            after_tools=AntiOverexplore(sessions=self.sessions, trace=self.trace))
        self.assertEqual(answer, ("at the store", ["D1:1"]))
        self.assertEqual(frozen, self.start)
        self.assertEqual(requests[0]["messages"], self.start)
        self.assertEqual([r["tool_choice"] for r in requests], ["auto", "auto", "none"])
        self.assertTrue(all(r["messages"][0] == self.start[0] for r in requests))
        self.assertEqual([sum(m["role"] == "user" for m in r["messages"]) for r in requests], [1, 1, 1])
        self.assertEqual(execute.call_count, 2)
        self.assertTrue(self.trace.row["interventions"][-1]["early_stop"])
        self.assertEqual(self.trace.row["rounds"][1]["tool_results"], [reply(second, "[]")])
        self.assertEqual(self.trace.finalize(*answer)["n_steps"], 2)

    def test_absence_streak_ignores_navigation_only_batches_and_uses_neutral_note(self):
        policy = AntiOverexplore(sessions=self.sessions, trace=self.trace)
        messages = [self.start[0], {"role": "user", "content": '{"question":"What is the name of my hamster?"}'}]
        for number, tool, content, streak in (
            (1, "edges_by_tag", '["D1:1:Unrelated"]', 1),
            (2, "query_event_keywords", '[{"key":"hiking"}]', 0),
            (3, "query_topic_events", '[]', 0),
            (4, "edges_by_tag", '["D2:1:Unrelated"]', 1),
            (5, "query_event_context", '["D3:1:Unrelated"]', 2),
        ):
            messages, stop = self.batch(policy, number, messages, (call(number, tool), content))
            event = self.trace.row["interventions"][-1]
            self.assertEqual(event["absence_stalled_rounds"], streak)
            self.assertEqual(stop, streak == 2)
            self.assertEqual(messages[0], self.start[0])
        self.assertEqual(event["reason"], "target_not_seen_after_unrelated_turns")
        self.assertFalse(event["target_seen"])
        self.assertEqual(payload(messages)["exploration_note"],
                         "Answer using the evidence collected so far. The search was not exhaustive.")

    def test_cap_does_not_forward_unanswered_parallel_tool_call(self):
        llm = LLM.__new__(LLM)
        llm.trace = None
        llm.chat_with_tool = Mock(side_effect=[completion(assistant(call(1), call(2))),
            completion({"role": "assistant", "content": '{"mode":"navigate"}'})])
        execute = Mock(return_value=[reply(call(1), "[]")])
        result = llm.chat_with_tools_once(first_messages=self.start, tools=[{}], execute_tool=execute,
            max_tool_calls=1, after_tools=AntiOverexplore(sessions=self.sessions))
        self.assertEqual(result, ("no information available", []))
        execute.assert_called_once_with([call(1)])
        final = llm.chat_with_tool.call_args.kwargs
        self.assertEqual(final["tool_choice"], "none")
        self.assertEqual(final["messages"][-2]["tool_calls"], [call(1)])

    def test_no_callback_preserves_legacy_final_prompt(self):
        llm = LLM.__new__(LLM)
        llm.trace = None
        llm.chat_with_tool = Mock(return_value=completion({"role": "assistant",
            "content": '{"mode":"answer","answer":"yes","supports":[]}'}))
        llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"}, category=1, max_rounds=1)
        request = llm.chat_with_tool.call_args.kwargs
        self.assertEqual(request["messages"][0]["content"], Prompts.ANSWER_SYSTEM_PROMPT_FINAL)
        self.assertEqual(request["tool_choice"], "auto")

    def test_direct_answer_does_not_intervene_and_round_cap_keeps_the_frozen_prompt(self):
        llm = LLM.__new__(LLM)
        llm.trace = None
        done = completion({"role": "assistant", "content": '{"mode":"answer","answer":"ok","supports":[]}'})
        llm.chat_with_tool = Mock(return_value=done)
        callback = Mock()
        self.assertEqual(llm.chat_with_tools_once(first_messages=self.start, tools=[{}], max_rounds=1,
                                                  after_tools=callback), ("ok", []))
        callback.assert_not_called()
        self.assertEqual(llm.chat_with_tool.call_args.kwargs["messages"], self.start)
        self.assertEqual(llm.chat_with_tool.call_args.kwargs["tool_choice"], "none")


if __name__ == "__main__":
    unittest.main()
