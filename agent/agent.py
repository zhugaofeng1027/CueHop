import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import json
import random
import re
from typing import Dict, Any
import numpy as np
from prompts import schema as json_scheme
from prompts.prompts import Prompts
from common.utils import topk_answers_by_similarity
from common import config
from llm.controller import LLM
from memory.controller import MemoryController
from memory.system import MemorySystem, KeyNode, EpisodeEvent, Link
from agent.tools import TOOLS, ToolBridge
import logging
logger = logging.getLogger(__name__)
class Agent:
    def __init__(self, llm: LLM, memory_system: MemorySystem, memory_controller: MemoryController,
                 *, dataset=None, keep_assistant_turns=False):
        self.llm = llm
        self.dataset = config.dataset if dataset is None else dataset
        self.keep_assistant_turns = keep_assistant_turns
        self.memory = memory_system
        self.memory_controller = memory_controller
        self.tools = TOOLS
        self.tool_bridge = ToolBridge(memory_controller)

        self.episode_link_num = 0
        self.tags = set()

    # ---------- Core utility: one tool-calling turn (with automatic tool execution) ----------
    def _chat_with_tools(self, system_prompt: str, user_obj: dict, category, *, before_answer=None,
                         execute_tool=None, stop_after_tools=None):
        return self.llm.chat_with_tools_once(
            system_prompt=system_prompt,
            user_obj=user_obj,
            tools=self.tools,
            tool_choice="auto",
            execute_tool=execute_tool or self.tool_bridge.call,
            temperature=0.0,
            category=category,
            model=config.RE_MODEL,
            before_answer=before_answer,
            stop_after_tools=stop_after_tools,
        )

    @staticmethod
    def question_format(dataset, qa):
        if dataset == "locomo":
            if qa.get("category") == 5:
                question = qa['question'] + " Select the correct answer: {} or {}. "
                if random.random() < 0.5:
                    question = question.format('Not mentioned in the conversation', qa['adversarial_answer'])
                else:
                    question = question.format(qa['adversarial_answer'], 'Not mentioned in the conversation')
            elif qa.get("category") == 2:
                question = qa['question']
            elif qa.get("category") == 1:
                question = qa['question'] + (" No extra explanations. ")
            elif qa.get("category") == 3:
                question = qa['question'] + (" Give reasons with original text. ")
            else:
                question = qa['question']
        else:
            question = qa['question']

        return question

    def answer_question_with_time(self, question, question_time, question_keys, category):
        events_time = self.memory_controller.get_time_event(question_time)
        events_time_originlist = list()
        for time in events_time:
            events_time_originlist.append(time.split("-")[0].strip())
        if len(events_time) < config.TIME_EVENT_LIMIT:
            similar_sentences = []
            queried_origin = []
            for id in events_time:
                id_origin = self.memory.episode_events[id].origin
                if id_origin in queried_origin:
                    continue
                similar_sentences.append("Time:"+self.memory.episode_events[id].time+" "+id+":"+self.memory.episode_events[id].text)
                queried_origin.append(id_origin)

            ans_input = {
                "question": question,
                "similar_sentence": similar_sentences,
            }
            return ans_input

        else:
            query_answers = self.memory_controller.evaluate_relations_over_graph(question_keys.get("keywords"))
            full_ma = query_answers.get("full_matches")
            part_ma = query_answers.get("partial_matches")
            similar_sentence = []
            queried_origin = []

            def _collect(m):
                origin0 = m.get("origin")[0]
                if origin0 not in events_time_originlist or origin0 in queried_origin:
                    return
                ev = self.memory.episode_events[m.get("value_id")]
                similar_sentence.append("Time:" + ev.time + " " + m.get("value_id") + ":" + m.get("value_text"))
                queried_origin.append(origin0)

            for m in full_ma:
                _collect(m)
            for m in part_ma:
                if m.get("matched_keys") >= 1:
                    _collect(m)
            ans_input = {
                "question": question,
                "similar_sentence": similar_sentence,
            }
            return ans_input

    def answer_question_with_time_lm(self, question, question_emb, query_answers, question_time, question_keys, category,
                                     *, stage3=None):
        # LM-specific temporal handling
        events_time = self.memory_controller.get_time_event(question_time)
        events_time_originlist = list()
        for time in events_time:
            events_time_originlist.append(time.split("-")[0].strip())
        if len(events_time) < config.K2:
            similar_sentences = []
            queried_origin = []
            for id in events_time:
                id_origin = self.memory.episode_events[id].origin
                if id_origin in queried_origin:
                    continue
                similar_sentences.append("Time:"+self.memory.episode_events[id].time+" "+id+":"+self.memory.episode_events[id].text)
                queried_origin.append(id_origin)
            temporal_rank = getattr(stage3, "rank_temporal_evidence", None)
            if temporal_rank is not None:
                similar_sentences = temporal_rank(similar_sentences)
            ans_input = {
                "question": question,
                "key_sentences": similar_sentences,
                "current_date": question_time.split(",")[0].strip() if question_time else None,  # current date (the "today" at question time)
            }
            return ans_input, events_time
        else:
            hybrid = getattr(stage3, "hybrid_entry", None)
            hybrid_result = hybrid(question_emb, query_answers, question_keys,
                                   allowed_origins=events_time_originlist) if hybrid is not None else None
            if hybrid_result is not None:
                top_ids, top_texts, top_embs = hybrid_result
            else:
                full_ma = query_answers.get("full_matches")
                part_ma = query_answers.get("partial_matches")
                similar_sentence_embs = []
                similar_sentence_ids = []
                similar_sentence = []
                queried_origin = []

                def _collect(m):
                    origin0 = m.get("origin")[0]
                    if origin0 not in events_time_originlist or origin0 in queried_origin:
                        return
                    ev = self.memory.episode_events[m.get("value_id")]
                    similar_sentence.append("Time:" + ev.time + " " + m.get("value_id") + ":" + m.get("value_text"))
                    similar_sentence_embs.append(ev.embedding)
                    similar_sentence_ids.append(m.get("value_id"))
                    queried_origin.append(origin0)

                for m in full_ma:
                    _collect(m)
                for m in part_ma:
                    if m.get("matched_keys") >= 1:
                        _collect(m)
                if len(similar_sentence_embs) > config.K1:
                    similar_sentence_embs = np.vstack(similar_sentence_embs)
                    top_ids, _, top_embs, top_texts = topk_answers_by_similarity(question_emb, similar_sentence_embs, similar_sentence_ids,
                                                                                      k=config.K1, answer_texts=similar_sentence)
                else:
                    top_texts = similar_sentence
                    top_ids = similar_sentence_ids
                    top_embs = similar_sentence_embs
            seen_prefixes = set()
            pattern = re.compile(r'^(.+)-\d+$')
            deduplicated_ids, deduplicated_texts, deduplicated_embs = [], [], []
            for idx, tid in enumerate(top_ids):
                match = pattern.match(tid)
                prefix = match.group(1) if match else tid
                if prefix in seen_prefixes:
                    continue
                seen_prefixes.add(prefix)
                deduplicated_ids.append(tid)
                deduplicated_texts.append(top_texts[idx])
                if len(top_embs) > 0:
                    deduplicated_embs.append(top_embs[idx])
            top_ids, top_texts, top_embs = deduplicated_ids, deduplicated_texts, deduplicated_embs
            local = stage3.rank("timed", self, question_emb, question_keys, top_ids, top_texts, top_embs) if stage3 else None
            if local is not None:
                top_ids, top_texts, tag_scorer = local
            elif len(top_ids) > config.K2:
                top_ids, top_embs, top_texts = self.select_finegrained_sentence_sort(question, question_emb, top_texts,
                                                                                     top_ids, top_embs)
                if config.MODEL_NAME in ("gemini", "google/gemini-2.5-flash"):
                    top_ids2, top_embs2, top_texts2 = self.select_finegrained_sentence(question, question_emb, top_texts,
                                                                                       top_ids, top_embs)
                    all_ids = top_ids + top_ids2
                    all_texts = top_texts + top_texts2
                    merged = {}
                    for i, t in zip(all_ids, all_texts):
                        merged.setdefault(i, t)
                    top_ids = list(merged.keys())
                    top_texts = list(merged.values())
                sort_ids = top_ids
            queried_similar_sentence_ids = self.extract_id_prefixes(top_ids)
            tag_options = {"score_tags": tag_scorer} if local is not None else {}
            key_candidates, key_tag_sentences_id, key_tag_sentences = self.select_key_tag(
                question, question_keys, queried_similar_sentence_ids, **tag_options)
            self.memory_controller.set_queried_events(top_ids)
            ans_input = {
                "question": question,
                "key_sentences": top_texts,
                "current_date": question_time.split(",")[0].strip() if question_time else None,  # current date (the "today" at question time)
            }
            return ans_input, top_ids

    def get_time(self,question_time):
        # 1) "YYYY-MM-DD, YYYY-MM-DD"
        YMD_RANGE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}, \d{4}-\d{2}-\d{2}$")
        # 2) "MM-DD, MM-DD"
        MD_RANGE_RE = re.compile(r"^\d{2}-\d{2}, \d{2}-\d{2}$")
        qt_str = str(question_time).strip()

        valid = (
                qt_str == "" or
                qt_str == "''" or
                YMD_RANGE_RE.match(qt_str) is not None or
                MD_RANGE_RE.match(qt_str) is not None
        )

        if not valid:
            question_time = None
        return question_time


    @staticmethod
    def normalize_event_id(value):
        """Drop a trailing alphabetic speaker suffix such as ``:user`` or ``:Joanna``.

        Turn variants like ``D1:7-2`` keep their numeric suffix (the character
        after the last colon is a digit), so they are not mistaken for speakers.
        """
        if not isinstance(value, str):
            return None
        parts = value.rsplit(":", 1)
        if len(parts) > 1 and parts[1] and not parts[1][0].isdigit():
            return parts[0]
        return value

    @classmethod
    def match_event_id(cls, answer_id, candidate_id):
        answer = cls.normalize_event_id(answer_id)
        candidate = cls.normalize_event_id(candidate_id)
        if not answer or not candidate:
            return False
        return candidate == answer or candidate.startswith(answer + "-")

    def extract_id_prefixes(self, id_list):
        """
        Extract the prefix of an id list (drop the -<number> suffix).
        e.g. ['D1:1-1', 'D1:1-2', 'D2:3'] -> ['D1:1', 'D1:1', 'D2:3']
        """
        prefixes = []
        pattern = re.compile(r'^(.+)-\d+$')
        for id_str in id_list:
            match = pattern.match(id_str)
            if match:
                prefixes.append(match.group(1))
            else:
                prefixes.append(id_str)
        return prefixes

    def select_topic(self, question_emb):
        similar_topic_embs = np.vstack(self.memory.topic_embeddings)
        top_tids, _, top_tembs, top_topic_texts = topk_answers_by_similarity(question_emb, similar_topic_embs,
                                                                             self.memory.topic_id_list,
                                                                             k=config.TOPIC_K,
                                                                             answer_texts=self.memory.topic_sentence_list)
        return top_topic_texts

    def select_finegrained_sentence(self, question, question_emb, coarse_sentences, coarse_ids, coarse_sentence_embs):
        sort_ids = []
        selected_list = []
        emb_list = []
        text_list = []
        # above the number of fine-grained sentence
        if len(coarse_ids) > config.K2:
            ans_input2 = {
                "question": question,
                "similar_sentence": coarse_sentences,
            }

            question_out = self.llm.chat_text(
                messages=[{"role": "system", "content": Prompts.ANSWER_SORT_PROMPT2},
                          {"role": "user", "content": json.dumps(ans_input2, ensure_ascii=False)}],
                model=config.RE_MODEL
            )



            if question_out is None:
                pass  # no LLM ranking returned; fall through to the similarity fallback below
            else:
                sort_ids = question_out.get("events")

                logger.info(f"[sort] {question_out}")

                text_list = []
                emb_list = []
                selected_list = []
                if sort_ids != None:
                    for id in sort_ids:
                        match_idx = None
                        for i, tid in enumerate(coarse_ids):
                            # exact match, or tid prefixed by "id-", e.g. id="D32:6", tid="D32:6-2"
                            if self.match_event_id(id, tid):
                                match_idx = i
                                break
                        if match_idx is not None:

                            text_list.append(coarse_sentences[match_idx])
                            emb_list.append(coarse_sentence_embs[match_idx])
                            selected_list.append(coarse_ids[match_idx])
                else:
                    sort_ids = []

            # if select fails
            if len(sort_ids) == 0 or len(selected_list) == 0 or len(selected_list) > config.K2:
                if len(selected_list) != 0:
                    emb_list = np.vstack(emb_list)

                    selected_list, _, emb_list, text_list = topk_answers_by_similarity(question_emb, emb_list,
                                                                                 selected_list,
                                                                                 k=config.K2,
                                                                                 answer_texts=text_list)
                elif len(coarse_sentence_embs) != 0:
                    coarse_sentence_embs = np.vstack(coarse_sentence_embs)
                    selected_list, _, emb_list, text_list = topk_answers_by_similarity(question_emb, coarse_sentence_embs,
                                                                                 coarse_ids,
                                                                                 k=config.K2,
                                                                                 answer_texts=coarse_sentences)
        return selected_list, emb_list, text_list



    def select_finegrained_sentence_sort(self, question, question_emb, coarse_sentences, coarse_ids, coarse_sentence_embs):
        sort_ids = []
        selected_list = []
        emb_list = []
        text_list = []
        # above the number of fine-grained sentence
        if len(coarse_ids) > config.K2:
            ans_input2 = {
                "question": question,
                "similar_sentence": coarse_sentences,
            }

            question_out = self.llm.chat_text(
                messages=[{"role": "system", "content": Prompts.ANSWER_SORT_PROMPT},
                          {"role": "user", "content": json.dumps(ans_input2, ensure_ascii=False)}],
                model=config.RE_MODEL
            )

            if question_out is None:
                pass  # no LLM ranking returned; fall through to the similarity fallback below
            else:
                scores = question_out.get("relevance_scores")

                logger.info(f"[sort] {question_out}")

                evidence_dict = sorted(
                    ((k, v) for k, v in scores.items() if v != 0),
                    key=lambda kv: kv[1],
                    reverse=True
                )[:config.K2]

                sort_ids = [k for k, _ in evidence_dict]


                text_list = []
                emb_list = []
                selected_list = []
                if sort_ids != None:
                    for id in sort_ids:
                        match_idx = None
                        for i, tid in enumerate(coarse_ids):
                            if self.match_event_id(id, tid):
                                match_idx = i
                                break
                        if match_idx is not None:
                            text_list.append(coarse_sentences[match_idx])
                            emb_list.append(coarse_sentence_embs[match_idx])
                            selected_list.append(coarse_ids[match_idx])
                else:
                    sort_ids = []


            # if select fails
            if len(sort_ids) == 0 or len(selected_list) == 0 or len(selected_list) > config.K2:
                if len(selected_list) != 0:
                    emb_list = np.vstack(emb_list)

                    selected_list, _, emb_list, text_list = topk_answers_by_similarity(question_emb, emb_list,
                                                                                 selected_list,
                                                                                 k=config.K2,
                                                                                 answer_texts=text_list)
                elif len(coarse_sentence_embs) != 0:
                    coarse_sentence_embs = np.vstack(coarse_sentence_embs)
                    selected_list, _, emb_list, text_list = topk_answers_by_similarity(question_emb, coarse_sentence_embs,
                                                                                 coarse_ids,
                                                                                 k=config.K2,
                                                                                 answer_texts=coarse_sentences)
        return selected_list, emb_list, text_list


    def select_key_tag(self, question, question_keys, queried_similar_sentence_ids, *, score_tags=None):
        key_candidates = []
        key_tag_sentences = []
        key_tag_sentences_id = []
        for s in question_keys.get("keywords"):
            # [fix] use the raw key (consistent with stored keys and qmap); lemmatize lowercases + stems,
            # which would mismatch the raw-stored keys (proper nouns / plurals / past tense missed).
            key = s["id"]
            tag = self.memory.get_tag_list(key)
            if len(tag) != 0:
                if len(tag) > config.TAG_MAX:
                    ans_input_tag = {
                        "question": question,
                        "keyword": key,
                        "tags": tag
                    }

                    key_out = {"tag_scores": score_tags(key, tag)} if score_tags is not None else self.llm.chat_text(
                        messages=[
                            {"role": "system", "content": Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT},
                            {"role": "user", "content": json.dumps(ans_input_tag, ensure_ascii=False)},
                        ],
                        model=config.RE_MODEL, )


                    if key_out is None:
                        key_candidates.append({"key": key, "tags": tag})
                    else:
                        scores = key_out.get("tag_scores")

                        logger.info(f"[sort] {scores}")

                        tag_dict = sorted(
                            ((k, v) for k, v in scores.items() if v != 0),
                            key=(lambda kv: (-kv[1], kv[0])) if score_tags is not None else (lambda kv: -kv[1]),
                        )[:config.TAG_LIMIT]
                        tag_list = []

                        for k, v in tag_dict:
                            tag_list.append(k)
                            if v >= 0.7:
                                text_queried, tagids, _ = self.memory_controller.event_by_tag(key, k, "")
                                selected_sentences = []
                                for i in range(len(tagids)):
                                    if tagids[i] in queried_similar_sentence_ids:
                                        continue
                                    selected_sentences.append(text_queried[i])
                                    queried_similar_sentence_ids.append(tagids[i])
                                key_tag_sentences.append(f"key:{key},tag:{k}:{selected_sentences}")
                                key_tag_sentences_id.extend(tagids)
                        key_candidates.append({"key": key, "tags": tag_list})
                else:
                    key_candidates.append({"key": key, "tags": tag})
        return key_candidates, key_tag_sentences_id, key_tag_sentences



    def answer_question(self, question: str, category=0, question_emb=None, override_question_time=None,
                        lm_current_date=None, *, policy=None, stage3=None) -> Dict[str, Any]:
        self.memory_controller.question_emb = question_emb
        if getattr(self.memory_controller, "current_question", None) is None:
            self.memory_controller.current_question = question
        question_keys = self.extract_question_keys(question)
        self.memory_controller.set_queried_keywords(question_keys.get("keywords"))
        query_answers = self.memory_controller.evaluate_relations_over_graph(question_keys.get("keywords"))
        # if an override is given (LM temporal question_date anchor) use it; otherwise use the LLM-extracted time
        if override_question_time:
            question_time = override_question_time
        else:
            question_time = question_keys.get("question_time")

        if question_time:
            question_time = self.get_time(question_time)

        _lm_time_done = False
        if question_time:
            if self.dataset == "LM":
                # LM temporal handling
                ans_input, _ = self.answer_question_with_time_lm(
                    question, question_emb, query_answers, question_time, question_keys, category, stage3=stage3)
                _lm_time_done = len(ans_input.get("key_sentences", [])) > 0
            else:
                # locomo temporal handling
                ans_input = self.answer_question_with_time(question, question_time, question_keys, category)
                temporal_rank = getattr(stage3, "rank_temporal_evidence", None)
                if temporal_rank is not None:
                    ans_input["similar_sentence"] = temporal_rank(ans_input["similar_sentence"])

        if (not _lm_time_done) and ((not question_time) or len(ans_input.get("similar_sentence", [])) == 0):
            hybrid = getattr(stage3, "hybrid_entry", None)
            hybrid_result = hybrid(question_emb, query_answers, question_keys) if hybrid is not None else None
            if hybrid_result is not None:
                top_ids, top_texts, top_embs = hybrid_result
            else:
                similar_sentence = []
                full_ma = query_answers.get("full_matches")
                part_ma = query_answers.get("partial_matches")
                similar_sentence_embs = []
                similar_sentence_ids = []

                def _collect(m):
                    similar_sentence.append(m.get("value_id") + ":" + m.get("value_text"))
                    similar_sentence_embs.append(self.memory.episode_events[m.get("value_id")].embedding)
                    similar_sentence_ids.append(m.get("value_id"))

                for m in full_ma:
                    _collect(m)
                for m in part_ma:
                    if m.get("matched_keys") >= 2:
                        _collect(m)

                # coarse select
                if len(similar_sentence_embs) > config.K1:
                    similar_sentence_embs = np.vstack(similar_sentence_embs)
                    top_ids, _, top_embs, top_texts = topk_answers_by_similarity(question_emb, similar_sentence_embs, similar_sentence_ids,
                                                                                      k=config.K1, answer_texts=similar_sentence)
                else:
                    top_texts = similar_sentence
                    top_ids = similar_sentence_ids
                    top_embs = similar_sentence_embs

            # dedup: keep only the first item per distinct id-prefix
            seen_prefixes = set()
            pattern = re.compile(r'^(.+)-\d+$')
            deduplicated_ids, deduplicated_texts, deduplicated_embs = [], [], []
            for idx, tid in enumerate(top_ids):
                match = pattern.match(tid)
                prefix = match.group(1) if match else tid
                if prefix in seen_prefixes:
                    continue
                seen_prefixes.add(prefix)
                deduplicated_ids.append(tid)
                deduplicated_texts.append(top_texts[idx])
                if len(top_embs) > 0:
                    deduplicated_embs.append(top_embs[idx])
            top_ids, top_texts, top_embs = deduplicated_ids, deduplicated_texts, deduplicated_embs

            top_topic_texts = self.select_topic(question_emb)

            local = stage3.rank("main", self, question_emb, question_keys, top_ids, top_texts, top_embs) if stage3 else None
            if local is not None:
                top_ids, top_texts, tag_scorer = local
            elif len(top_ids) > config.K2:
                top_ids, top_embs, top_texts = self.select_finegrained_sentence(question, question_emb, top_texts, top_ids, top_embs)
                top_ids2, top_embs2, top_texts2 = self.select_finegrained_sentence_sort(question, question_emb, top_texts, top_ids, top_embs)
                all_ids = top_ids + top_ids2
                all_texts = top_texts + top_texts2

                # dedup via dict (key = id), keeping the first occurrence
                merged = {}
                for i, t in zip(all_ids, all_texts):
                    merged.setdefault(i, t)
                top_ids = list(merged.keys())
                top_texts = list(merged.values())

            queried_similar_sentence_ids = self.extract_id_prefixes(top_ids)
            tag_options = {"score_tags": tag_scorer} if local is not None else {}
            key_candidates, _, key_tag_sentences = self.select_key_tag(
                question, question_keys, queried_similar_sentence_ids, **tag_options)

            self.memory_controller.set_queried_events(top_ids)
            ans_input = {
                "question": question,
                "key_sentences": top_texts,
                "keys_candidates": key_candidates,
                "key_tag_sentences": key_tag_sentences,
                "similar_topic": top_topic_texts
            }
            # inject current_date (=question_date) on the main path as the "now" anchor for temporal questions
            if lm_current_date:
                ans_input["current_date"] = lm_current_date

        if category == 2:
            ans_input["question"] = (ans_input["question"]
                + " After identifying the corresponding event, "
                + "call query_conversation_time and calculate an absolute date grounded to the query conversation time, 'yesterday' of conversation time '7 May 2023' is '6 May 2023'. "
                + "For 'when' questions, accepted formats include: '7 May 2023', 'May 2023', '2023', "
                "'the week/Sunday before 25 May 2023' or else with no additional words. For 'how long' questions, do not compute or convert; return the duration exactly as written in the conversation.")
        elif category == 3:
            # open-ended questions are asked to give supporting reasons
            ans_input["question"] = ans_input["question"] + (" No extra explanations in 'answer'. Give reasons with original text in 'reason'. ")
        # LM uses the LM ANSWER system prompt (how-many/temporal rules + tool navigation); locomo uses the default one
        _answer_prompt = Prompts.ANSWER_SYSTEM_TOOL_PROMPT_LM if self.dataset == "LM" else Prompts.ANSWER_SYSTEM_TOOL_PROMPT
        if self.dataset == "locomo-plus":
            _answer_prompt += "\nFor a dialogue continuation, put the next natural reply in the JSON answer field. Use applicable memories; do not explain your retrieval process."
        before_answer = None
        if policy is not None:
            ans_input = policy.prepare(self, question_emb, ans_input, question_time=question_time)
            before_answer = policy.before_answer(self.llm)
        loop_options = {}
        if stage3 is not None:
            ans_input, loop_options = stage3.prepare(self, ans_input)
        ans_messages, evidence_support = self._chat_with_tools(
            _answer_prompt, ans_input, category, before_answer=before_answer, **loop_options)
        support_origin = self.memory.get_support_origin(evidence_support)
        return ans_messages, support_origin

    def extract_question_keys(self, questions: str):
        question_prompt = Prompts.extract_question_key_prompt(json.dumps(questions, ensure_ascii=False))
        question_out = self.llm.chat_text(
            messages=[{"role": "system", "content": Prompts.QUESTION_KEY_SYSTEM_PROMPT},
                      {"role": "user", "content": question_prompt}],
            model=config.RE_MODEL
        )
        return question_out

    @staticmethod
    def _normalize_sentence_ids(rewrite_out):
        # normalize each sentence id to "{origin}-{seq}" (per-origin sequence from 1 in appearance order).
        # fixes the LLM omitting "-seq" under large batches (e.g. origin=D51:3 emits id=D51:3, should be D51:3-1), which makes
        # the id invalid (schema requires ^D\d+:\d+-\d+$). Idempotent on already-valid batch=1 output.
        if not isinstance(rewrite_out, dict):
            return
        sents = rewrite_out.get("sentence")
        if not isinstance(sents, list):
            return
        from collections import defaultdict
        cnt = defaultdict(int)
        for s in sents:
            if isinstance(s, dict) and s.get("origin"):
                cnt[s["origin"]] += 1
                s["id"] = f"{s['origin']}-{cnt[s['origin']]}"

    def rewrite(self, text:str):
        rewrite_prompt = Prompts.extract_rewrite_prompt(json.dumps(text, ensure_ascii=False))
        rewrite_out = self.llm.chat_text(
            messages=[{"role": "system", "content": Prompts.REWRITE_SYSTEM_PROMPT},
                      {"role": "user", "content": rewrite_prompt}],
        )
        # [fix] chat_text already returns a parsed dict; drop the redundant json.loads here (json.loads on a dict raises TypeError);
        # JSON parsing is done inside llm.chat_text.
        self._normalize_sentence_ids(rewrite_out)  # [batch>1] fix the "-seq" of ids
        flag,err = json_scheme.check_rewrite_json(rewrite_out, text)
        max_tries = 3
        last_err = err

        if not flag:
            for attempt in range(1, max_tries + 1):
                rewrite_out = self.llm.chat_text(
                    messages=[
                        {"role": "system", "content": Prompts.REWRITE_SYSTEM_PROMPT + "The previous run failed with the following error:"  + last_err},
                        {"role": "user", "content": rewrite_prompt},
                    ],
                    temperature=1.0,
                )
                self._normalize_sentence_ids(rewrite_out)  # [batch>1] fix the "-seq" of ids
                flag, err = json_scheme.check_rewrite_json(rewrite_out, text)
                if flag:
                    break
                else:
                    last_err = err  # keep the last error message for logging/handling

        return rewrite_out

    def rewrite_sample(self, sample: dict, rewrite_path: str, session_id_ref: int = 0):
        # [LM] for LM, rewrite config.LM_REWRITE_BATCH sessions together per call
        #   batch=1  -> key is session_i (per-session, compatible with existing files + per-session readers)
        #   batch>1  -> key is session_first-session_last (merged batch, needs the robust readers)
        if self.dataset == "LM":
            session_items = list(sample.items())
            i = 1
            batch_size = config.LM_REWRITE_BATCH
            for batch_start in range(0, len(session_items), batch_size):
                if i < session_id_ref:
                    i += 1
                    continue
                batch = session_items[batch_start:batch_start + batch_size]
                batch_session_ids = [sid for sid, _ in batch]
                batch_text = "\n\n".join([f"Session {sid}:\n{text}" for sid, text in batch])
                if len(batch) == 1:
                    batch_identifier = batch_session_ids[0]
                else:
                    batch_identifier = f"{batch_session_ids[0]}-{batch_session_ids[-1]}"
                self.rewrite_sentence(batch_identifier, batch_text, rewrite_path)
                i += 1
            return
        i=1
        for session_id, session in sample.items():
            #
            if i<session_id_ref:
                i += 1
                continue
            self.rewrite_sentence(session_id, session, rewrite_path)
            i+=1




    def rewrite_sentence(self, session_id: int, text: str, rewrite_path: str):
        rewritten_sentences = self.rewrite(text)
        file_name = rewrite_path # "result_rewrite.json"
        with open(file_name, "a", encoding="utf-8") as f:
            record = {session_id: rewritten_sentences}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


    def extract_keyword_sample(self, keyword_path: str, rewrite_path:str, ref_id:int = 0):
        self.extract_keyword(keyword_path, rewrite_path, ref_id)


    def extract_keys(self, text: str):
        keys_prompt = Prompts.extract_keyword_prompt(json.dumps(text, ensure_ascii=False), json.dumps(list(self.tags), ensure_ascii=False))
        keys_out = self.llm.chat_text(
            messages=[{"role": "system", "content": Prompts.KEYWORD_SYSTEM_PROMPT},
                      {"role": "user", "content": keys_prompt}],
        )
        # [fix] chat_text already returns a parsed dict; drop the redundant json.loads here (json.loads on a dict raises TypeError);
        # JSON parsing is done inside llm.chat_text.
        flag, err = json_scheme.check_key_json(keys_out, text)

        max_tries = 3
        last_err = err

        if not flag:
            for attempt in range(1, max_tries + 1):
                keys_out = self.llm.chat_text(
                    messages=[
                        {"role": "system", "content": Prompts.KEYWORD_SYSTEM_PROMPT+ "The previous run failed with the following error:"  + last_err},
                        {"role": "user", "content": keys_prompt},
                    ],
                    temperature=0.5,
                )
                # [fix] chat_text already returns a parsed dict; drop the redundant json.loads
                flag, err = json_scheme.check_key_json(keys_out, text)
                if flag:
                    break
                else:
                    last_err = err  # keep the last error
                    if attempt == max_tries:
                        flag, err = json_scheme.check_key_json(keys_out, text, replace=True)

        # final safety check: ensure we return a dict object, not a string
        if isinstance(keys_out, str):
            logger.warning("extract_keys: keys_out is still a string, attempting final extraction")
            try:
                keys_out = self.memory_controller.extract_json_from_content(keys_out)
            except (json.JSONDecodeError, ValueError) as e:
                logger.error(f"extract_keys: failed to parse final result: {e}")
                # return an empty structure instead of a string
                keys_out = {"sentence": []}

        return keys_out

    def extract_keyword(self, keyword_path: str, rewrite_path:str, ref_id:int):
        file_name = rewrite_path # "result_rewrite.json"
        record_rewrite = []
        with open(file_name, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                record_rewrite.append(record)

        file_name = keyword_path # "result_keyword2.json"
        with open(file_name, "a", encoding="utf-8") as f:
            for i in range(len(record_rewrite)):
                if i < ref_id:
                    continue
                # a rewrite record key may be session_i (batch=1) or session_first-session_last (batch>1),
                # so take the record's single value instead of a fixed session_{i+1} key (equivalent for plain-key files, no breakage).
                session_dict = record_rewrite[i]
                session_data = next(iter(session_dict.values())) if session_dict else None
                if session_data is None:
                    # write a null placeholder to keep line-index alignment with store_keyword (store_event_new handles keys=None)
                    logger.warning(f"record_rewrite[{i}] value is None; writing null placeholder")
                    f.write("null\n")
                    continue
                # feed only {id, text} to extract_keys, dropping the rewrite-stage tag/origin/topic/time,
                # to avoid leaking existing tag/topic into the keyword-extraction prompt (the LLM would copy them).
                sentences = session_data.get("sentence") or []
                filtered_sentences = []
                for sentence in sentences:
                    if isinstance(sentence, dict):
                        filtered_sentences.append({"id": sentence.get("id"), "text": sentence.get("text")})
                    else:
                        filtered_sentences.append(sentence)
                keys_out = self.extract_keys(filtered_sentences)
                f.write(json.dumps(keys_out, ensure_ascii=False) + "\n")



    def store_keyword(self, keyword_path: str, rewrite_path:str,) -> None:
        file_name = rewrite_path # "result_rewrite.json"
        records_event = []
        with open(file_name, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                records_event.append(record)

        file_name = keyword_path # "result_keyword.json"
        records_key = []

        with open(file_name, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                records_key.append(record)

        for i in range(len(records_key)):
            # a rewrite record key may be session_i or session_first-session_last,
            # take the record's single value (equivalent to .get(session_{i+1}) for plain-key files, no breakage).
            ev = records_event[i]
            events = next(iter(ev.values())) if ev else None
            self.store_event_new(events, records_key[i], i+1)


    def store_event_new(self, events, keys,  session_id):
        # [guard] skip the whole session only when events (rewrite) is None: no events means no topic/episode, so no misalignment with embeddings
        if events is None:
            logging.warning(f"store_event_new: session_{session_id} events is None; skipping this session")
            return
        conversation_time = events.get("conversation_time")
        topic_sentences = events.get("topics")
        personal_sentences = events.get("personal_sentences")
        # [removed] summary->semantic memory build: summary is never queried (query_semantic_information is not in the TOOLS given to the LLM), so the whole block is removed.
        # keys is still used by the keyword-link block below (keys.get("sentence")), so keys=None is guarded there.

        episode_events = events.get("sentence")
        eid_topic_dict = {}

        if isinstance(episode_events, list):
            for ee in episode_events:
                id = ee.get("id")
                origin = ee.get("origin")
                time = ee.get("time")
                topics = ee.get("topic")


                prefix = origin.split(":")[0]  # "D1"
                ids = [x.strip() for x in origin.split(",")]
                embedding = self.memory.embeddings[id]
                if len(ids) != 1:
                    text = ""
                    for i in ids:
                        text = text + self.memory.raw_text[prefix].get(i)
                else:
                    origin = re.findall(r'D\d+:\d+', origin)[0]
                    text = self.memory.raw_text[prefix].get(origin)

                # [LM] for LM, store only the user's sentences
                if self.dataset == "LM" and not self.keep_assistant_turns:
                    if text is None:
                        continue
                    if text.split(":", 1)[0].strip() != "user":
                        continue
                ee_event = EpisodeEvent(id, text, origin, embedding, time=time, conv_time=conversation_time)
                ee_event.tag_t = ee.get("tag")
                self.memory.episode_events[id] = ee_event
                try:
                    self.memory.add_event_time(id,time)
                except Exception as _e:
                    # guard: some samples rewrite to unparseable dates; skip time indexing instead of crashing
                    logging.warning(f"add_event_time skip {id} time={time!r}: {_e}")
                eid_topic_dict[id] = topics

        self.memory.add_topics(topic_sentences, eid_topic_dict, session_id)

        for ps in personal_sentences:
            pid = f"D{session_id}:" + ps.get("id")
            ptext = ps.get("text")
            porigin = ps.get("origin")
            ptag = ps.get("tag")
            person = ps.get("person")
            self.memory.add_personal_information(pid,ptext,porigin,ptag,person)

        # [guard] keys=None (the keyword file line is null) means no keyword links; skip this block; topic/episode already registered above
        keywords = keys.get("sentence") if keys is not None else None

        i = 0
        for s in (keywords or []):
            sentence_id = s.get("sentence_id")
            ks = s.get("keyword")
            if sentence_id not in self.memory.episode_events.keys():
                continue
            tag = self.memory.episode_events[sentence_id].tag_t #s.get("tag")
            origin_add = self.memory.episode_events[sentence_id].origin
            # [batch>1] look up raw text by the origin's own prefix (e.g. D5:3->D5), not the record index session_id;
            # otherwise cross-session sentences in a merged batch are looked up under the wrong D{session_id} -> None.split crash.
            _prefix = origin_add.split(":")[0]
            speaker = self.memory.raw_text.get(_prefix).get(origin_add).split(":", 1)[
                0].strip()
            if speaker not in ks:
                ks.append(speaker)
            for k in ks:
                if k not in self.memory.keys:
                    key_node = KeyNode(k)
                    self.memory.keys[k] = key_node
                link = Link(k, sentence_id, "episode", tag)
                self.memory.episode_links[f"el{i + self.episode_link_num}"] = link
                self.memory.keys[k].add_tag(tag, sentence_id)
                ori = self.memory.episode_events[sentence_id].origin
                self.memory.key_to_values[k].add((sentence_id, ori))
                self.memory.add_tag(tag, sentence_id, k)
                self.memory.episode_events[sentence_id].add_tag(tag, sentence_id)
                i += 1

        self.episode_link_num = self.episode_link_num + i

    def store_raw_text(self, raw_text, conv_embeddings=None, topic_id_list=None, topic_embeddings=None):
        self.memory.store_raw_text(raw_text, conv_embeddings, topic_id_list, topic_embeddings)

def calculate_and(list1, list2):
    if not list2:
        return 0.0
    covered = set(list1) & set(list2)
    return round(len(covered) / len(list2) * 100, 2)

if __name__ == "__main__":

    list1 = ["D1:12", "D28:20", "D2:5", "D28:15", "D9:2", "D9:2", "D9:2", "D1:10", "D1:2", "D15:17", "D21:16", "D26:11", "D3:3", "D2:29", "D26:3", "D15:12", "D7:12", "D14:15", "D13:6", "D13:6", "D28:33", "D26:9", "D28:12", "D12:19", "D28:16", "D2:9", "D7:6", "D8:12", "D18:2", "D9:9", "D9:1", "D9:1", "D21:19", "D13:2", "D6:13", "D22:15", "D19:4", "D17:3", "D17:3", "D17:3", "D6:4", "D22:13", "D16:2", "D14:23", "D18:7", "D17:20", "D17:20", "D17:20", "D6:12", "D12:16", "D1:1", "D11:1", "D7:9", "D25:1", "D12:2", "D4:2", "D28:6", "D6:6", "D16:15", "D5:20", "D5:20", "D13:10", "D20:19", "D7:10", "D13:22", "D13:22", "D17:2", "D17:2", "D17:2", "D25:3", "D28:7", "D17:4", "D17:4", "D17:4", "D11:19", "D20:16", "D1:8", "D6:2", "D4:9", "D10:14"]
    list2 = ["D1:10", "D1:11", "D1:12", "D3:4", "D4:9", "D10:9", "D20:2"]

    calculate_and(list1,list2)
