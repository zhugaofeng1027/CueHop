"""Per-question, opt-in inference traces. Neither Judge nor embeddings call this recorder."""

import json
import re
from copy import deepcopy
from time import perf_counter


TURN_ID = re.compile(r'\bD\d+:\d+\b')
EVIDENCE_FIELDS = ("key_sentences", "similar_sentence", "key_tag_sentences", "similar_topic",
                   "evidence_pairs", "evidence_brief")


def turn_ids(value):
    return list(dict.fromkeys(TURN_ID.findall(json.dumps(value, ensure_ascii=False))))


class InferenceTrace:
    def __init__(self, case, mode):
        self.started = perf_counter()
        self.row = dict(id=case["id"], dataset=case["dataset"], category=case["category"],
                        question=case["question"], exp_mode=mode, calls=[], rounds=[], interventions=[])

    def start(self, req):
        call = dict(model=req["model"], input=deepcopy(req["messages"]),
                    wrapper_attempts=0, errors=[], usage=None)
        self.row["calls"].append(call)
        return call

    @staticmethod
    def finish(call, response):
        usage = getattr(response, "usage", None)
        if usage is not None:
            call["usage"] = {field: getattr(usage, field, None)
                             for field in ("prompt_tokens", "completion_tokens")}
        call["response"] = [choice.message.model_dump() for choice in response.choices or []]

    def round(self, number, messages):
        initial = json.loads(messages[1 if messages[0]["role"] == "system" else 0]["content"])
        entries = {key: [dict(text=item, turn_ids=turn_ids(item)) for item in
                         (value if isinstance(value, list) else [value])]
                   for key in EVIDENCE_FIELDS if (value := initial.get(key)) is not None}
        tools = [dict(tool_call_id=m.get("tool_call_id"), name=m.get("name"), text=m["content"],
                      turn_ids=turn_ids(m["content"])) for m in messages if m["role"] == "tool"]
        row = dict(round=number, llm_call_index=len(self.row["calls"]), question=initial.get("question"),
                   evidence_texts=entries, prior_tool_results=tools)
        self.row["rounds"].append(row)
        return row

    def tool_results(self, round_row, tool_calls, results):
        if tool_calls:
            round_row["tool_calls"] = deepcopy(tool_calls)
            round_row["tool_results"] = deepcopy(results)

    def finalize(self, prediction, support):
        self.row.update(prediction=prediction, support=support, latency_sec=perf_counter() - self.started,
                        n_llm_calls=len(self.row["calls"]), n_answer_rounds=len(self.row["rounds"]),
                        n_steps=sum(bool(r.get("tool_calls")) for r in self.row["rounds"])
                        + sum(bool(r.get("extra_retrieval")) for r in self.row["interventions"]))
        for key in ("prompt_tokens", "completion_tokens"):
            values = [c["usage"].get(key) if c["usage"] else None for c in self.row["calls"]]
            self.row[key] = sum(values) if all(isinstance(n, int) for n in values) else None
        tokens = (self.row["prompt_tokens"], self.row["completion_tokens"])
        self.row["total_tokens"] = sum(tokens) if all(v is not None for v in tokens) else None
        self.row["latency_s"] = self.row["latency_sec"]
        return self.row
