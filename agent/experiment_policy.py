"""Mutually exclusive inference interventions for the fixed Stage 1 race."""

import json
import re

from common import config


_ADVICE = re.compile(r"\b(?:what (?:should|would) (?:i|you)|help me (?:choose|decide)|recommend(?:ation|ations)?|suggest(?:ion|ions)?|advice)\b", re.I)
_MULTI = re.compile(r"\b(?:list|in common|what (?:else|are (?:some|the different|the various))|which (?:ones|events|activities)|both|what did .+ and (?:why|how|when|what|which))\b", re.I)


class ExperimentPolicy:
    def __init__(self, mode, case, graph, sessions, encode, trace, *, alpha=0.5):
        self.mode = mode
        self.question = case["question"]
        self.category = case["category"]
        self.dataset = case["dataset"]
        self.graph, self.sessions, self.encode, self.trace = graph, sessions, encode, trace
        self.alpha = alpha

    def log(self, **detail):
        if self.trace is not None:
            self.trace.row["interventions"].append(dict(exp_mode=self.mode, **detail))

    def prepare(self, agent, vector, payload, *, question_time=None):
        if self.mode != "exp2_anti_hub":
            return payload
        from agent.anti_hub import baseline_entries_from_payload, retrieve_anti_hub

        field, entries = baseline_entries_from_payload(payload)
        temporal = question_time and (field == "similar_sentence" or
                     any(text.startswith("Time:") for _, text in entries))
        result = retrieve_anti_hub(self.graph, self.question, vector,
            k=config.K2 if self.dataset == "locomo-plus" else min(config.K2, max(6, len(entries))),
            llm=agent.llm, model=config.RE_MODEL, embed_queries=lambda queries: self.encode(queries, "query"),
            baseline_entries=entries, intent="continuation" if self.dataset == "locomo-plus" else "auto",
            eligible_ids=agent.memory_controller.get_time_event(question_time) if temporal else None, alpha=self.alpha)
        self.log(**result.metadata)
        if not result.event_ids:
            return payload
        agent.memory_controller.set_queried_events(result.event_ids)
        return {**payload, field: result.texts}

    def before_answer(self, llm):
        if self.mode == "exp1_completeness":
            from agent.completeness import should_followup

            if not should_followup(self.question, self.category, self.dataset):
                return None
        if self.mode == "exp3_slot_verify" and (self.dataset == "locomo-plus" or self.category in (
                3, "single-session-preference") or _ADVICE.search(self.question)):
            return None
        if self.mode not in ("exp1_completeness", "exp3_slot_verify", "exp4_constraint_pack"):
            return None
        return lambda messages, candidate: self.revise(llm, messages, candidate)

    def revise(self, llm, messages, candidate):
        index = next(i for i, msg in enumerate(messages) if msg["role"] == "user")
        initial = json.loads(messages[index]["content"])
        primary = "similar_sentence" if "similar_sentence" in initial else "key_sentences"

        if self.mode == "exp1_completeness":
            from agent.completeness import followup

            rows = followup(llm, self.question, self.category, self.dataset, self.graph, self.sessions, self.encode,
                            [*messages, {"role": "assistant", "content": json.dumps(candidate, ensure_ascii=False)}])
            self.log(gate_checked=True, added_turn_ids=[r["id"] for r in rows], extra_retrieval=bool(rows))
            if not rows:
                return None
            initial[primary] = [*initial.get(primary, []), *(
                f"Time:{r['session_date']} {r['id']}:{r['text']}" for r in rows)]
        else:
            from agent.evidence_experiments import apply_pairing, audit_evidence, build_brief, collect_evidence

            rows = collect_evidence(messages=messages, sessions=self.sessions)
            if self.mode == "exp3_slot_verify":
                note = audit_evidence(llm=llm, question=self.question, rows=rows, model=config.RE_MODEL)
                self.log(audited_turns=len(rows), mismatch=bool(note))
                if not note:
                    return None
                initial[primary] = ["[Verification Note] " + json.dumps(note, ensure_ascii=False),
                                    *initial.get(primary, [])]
            else:
                supports = candidate.get("supports")
                ids = {self.graph.episode_events[s].origin if s in self.graph.episode_events else s
                       for s in supports if isinstance(s, str)} if isinstance(supports, list) else set()
                selected = [row for row in rows if row["id"] in ids]
                # Pair only the candidate's selected turns; other retrieved turns still inform the brief.
                paired = apply_pairing(payload={}, sessions=self.sessions, extra_evidence=selected)
                wants_brief = (self.dataset == "locomo-plus" or self.category in (1, 3, "single-session-preference")
                               or _ADVICE.search(self.question) or _MULTI.search(self.question))
                brief = None
                if wants_brief:
                    brief_rows = collect_evidence(payload={**initial, **paired}, messages=messages, sessions=self.sessions)
                    brief = build_brief(llm=llm, question=self.question, rows=brief_rows, model=config.RE_MODEL)
                pairs = paired.get("evidence_pairs", [])
                self.log(paired_turns=[p["user"]["id"] for p in pairs], brief=bool(brief))
                if not pairs and not brief:
                    return None
                initial.update(paired)
                if brief:
                    initial["evidence_brief"] = {"Relevant Past Facts": brief["facts"],
                        "User Active Constraints": brief["active_constraints"], "Already Done": brief["already_done"]}

        changed = list(messages)
        changed[index] = {**messages[index], "content": json.dumps(initial, ensure_ascii=False)}
        return changed
