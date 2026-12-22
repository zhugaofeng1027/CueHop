"""Free local-cosine replacements for the pre-loop LLM rerankers (Stage 1 probe 2).

Replaces three LLM call sites with the local BGE encoder:
- Agent.select_finegrained_sentence / _sort: LLM fine-grained ranking -> cosine Top-K2
- Agent.select_key_tag: LLM tag scoring -> cosine(question, tag text)
- MemoryController.query_event_keywords_single: LLM tag scoring -> cosine(event embedding, tag text)

Selection budgets (K2, TAG_LIMIT, TAG_MAX) and the downstream event_by_tag fetches
are unchanged; only the scorer differs. patched_rankers() swaps the methods in for
the duration of a probe and restores them afterwards.
"""

import contextlib
import math

import numpy as np

from common import config

# Mirrors the LLM tag gate (score >= 0.7 on a 0-1 scale) at BGE cosine scale.
FETCH_THRESHOLD = 0.6

_encode = None
_vectors = {}  # tag text -> unit vector; the encoder is shared and deterministic


def set_encoder(encode):
    global _encode
    _encode = encode


def _unit(vector):
    try:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0:
        return None
    return vector / norm


def score_texts(reference_vector, texts):
    """Cosine(reference, text) per text; texts the encoder cannot embed score nothing."""
    reference = _unit(reference_vector)
    if reference is None or _encode is None or not texts:
        return {}
    missing = [text for text in texts if text not in _vectors]
    if missing:
        try:
            for text, vector in zip(missing, _encode(missing, "context")):
                unit = _unit(vector)
                if unit is not None:
                    _vectors[text] = unit
        except Exception:
            pass  # fall back to cached vectors only
    return {text: float(np.dot(reference, _vectors[text])) for text in texts if text in _vectors}


def _topk(question_emb, embs, ids, texts):
    from common.utils import topk_answers_by_similarity

    top_ids, _, top_embs, top_texts = topk_answers_by_similarity(
        np.asarray(question_emb, dtype=np.float32).reshape(-1), np.vstack(embs), ids,
        k=config.K2, answer_texts=texts)
    return top_ids, top_embs, top_texts


def select_finegrained(self, question, question_emb, coarse_sentences, coarse_ids, coarse_sentence_embs):
    """Cosine ranking at every pool size (the original fell back to cosine below K2)."""
    if not coarse_ids or question_emb is None or len(coarse_sentence_embs) == 0:
        return [], [], []
    return _topk(question_emb, coarse_sentence_embs, coarse_ids, coarse_sentences)


def select_finegrained_sort(self, question, question_emb, coarse_sentences, coarse_ids, coarse_sentence_embs):
    """Mirror the original contract: empty at or below K2, cosine Top-K2 above it."""
    if len(coarse_ids) <= config.K2:
        return [], [], []
    return select_finegrained(self, question, question_emb, coarse_sentences, coarse_ids, coarse_sentence_embs)


def select_key_tag(self, question, question_keys, queried_similar_sentence_ids):
    key_candidates = []
    key_tag_sentences = []
    key_tag_sentences_id = []
    reference = self.memory_controller.question_emb
    for s in question_keys.get("keywords") or []:
        key = s["id"]
        tag = self.memory.get_tag_list(key)
        if len(tag) == 0:
            key_candidates.append({"key": key, "tags": tag})
        elif len(tag) > config.TAG_MAX:
            scores = score_texts(reference, tag)
            if not scores:
                key_candidates.append({"key": key, "tags": tag})  # encoder unavailable: fail open
                continue
            tag_dict = sorted(((k, v) for k, v in scores.items() if v != 0),
                              key=lambda kv: (-kv[1], kv[0]))[:config.TAG_LIMIT]
            tag_list = []
            for k, v in tag_dict:
                tag_list.append(k)
                if v >= FETCH_THRESHOLD:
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


def query_event_keywords_single(self, event_id, key_list):
    key_candidates = self.memory.query_event_keywords(event_id)
    key_candidates_new = []
    reference = getattr(self.memory.episode_events.get(event_id), "embedding", None)
    for kdict in key_candidates:
        if kdict['key'] in self.queried_keyword:
            continue
        self.set_queried_keywords(kdict, tool=True)
        key = kdict['key']
        tag = kdict['tags']
        if len(tag) > config.TAG_MAX and (key not in key_list):
            scores = score_texts(reference, tag)
            if scores:
                tag_dict = sorted(((k, v) for k, v in scores.items() if v != 0),
                                  key=lambda kv: (-kv[1], kv[0]))[:config.TAG_LIMIT]
                selected_tags = [k for k, _ in tag_dict]
            else:
                selected_tags = list(tag[:config.TAG_LIMIT])  # encoder unavailable: keep stored order
            key_candidates_new.append({"key": key, "tags": selected_tags})
        else:
            key_candidates_new.append({"key": key, "tags": tag})
        key_list.append(key)
    return key_candidates_new, key_list


@contextlib.contextmanager
def patched_rankers():
    from agent.agent import Agent
    from memory.controller import MemoryController

    saved = ((Agent, "select_finegrained_sentence"), (Agent, "select_finegrained_sentence_sort"),
             (Agent, "select_key_tag"), (MemoryController, "query_event_keywords_single"))
    originals = {(cls, name): getattr(cls, name) for cls, name in saved}
    Agent.select_finegrained_sentence = select_finegrained
    Agent.select_finegrained_sentence_sort = select_finegrained_sort
    Agent.select_key_tag = select_key_tag
    MemoryController.query_event_keywords_single = query_event_keywords_single
    try:
        yield
    finally:
        for cls, name in saved:
            setattr(cls, name, originals[(cls, name)])
