"""M_entry: deterministic three-channel graph entry with RRF fusion.

Channels:
  1. softened lexical cue posting (no matched_keys >= 2 cliff),
  2. dense question/event cosine plus a light topic boost,
  3. inverse-degree weighted 2-step Event<->Key/Topic diffusion (optional PPR).

Only pre-stored graph vectors and postings are read; no API calls are made.
"""

import math
from collections import defaultdict

import numpy as np

from common import config


class HybridEntry:
    def __init__(self, graph, *, k1=None, k_dense=None, k_ppr=40, w_lex=1.0,
                 w_dense=1.0, w_ppr=0.6, alpha=0.5, ppr_rounds=2, ppr_seed=10,
                 topic_k=3, topic_bonus=0.05, enable_ppr=True):
        self.graph = graph
        self.k1 = config.K1 if k1 is None else k1
        self.k_dense = k_dense
        self.k_ppr = k_ppr
        self.w_lex, self.w_dense, self.w_ppr = w_lex, w_dense, w_ppr
        self.alpha, self.ppr_rounds, self.ppr_seed = alpha, ppr_rounds, ppr_seed
        self.topic_k, self.topic_bonus = topic_k, topic_bonus
        self.enable_ppr = enable_ppr

    @staticmethod
    def _cosine_rows(matrix, query):
        matrix = np.asarray(matrix, dtype=float)
        query = np.asarray(query, dtype=float).reshape(-1)
        if matrix.ndim != 2 or matrix.shape[1] != query.size:
            return None
        norms = np.linalg.norm(matrix, axis=1)
        qnorm = np.linalg.norm(query)
        if not np.isfinite(matrix).all() or not np.isfinite(query).all() or qnorm <= 0:
            return None
        valid = norms > 0
        scores = np.full(matrix.shape[0], -np.inf)
        scores[valid] = (matrix[valid] @ query) / (norms[valid] * qnorm)
        return scores

    def _topic_events(self):
        mapping = defaultdict(set)
        if getattr(self.graph, "topic_to_event", None):
            for tid, events in self.graph.topic_to_event.items():
                mapping[tid].update(events)
        for tid, topic in (getattr(self.graph, "topic_dict", None) or {}).items():
            mapping[tid].update(getattr(topic, "event_list", ()))
        return mapping

    def _topic_boost(self, question_emb, events):
        boost = {}
        temples = getattr(self.graph, "topic_embeddings", None)
        tids = getattr(self.graph, "topic_id_list", None) or []
        if temples is None or not tids:
            return boost
        matrix = np.asarray(temples, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(tids):
            return boost
        sims = self._cosine_rows(matrix, question_emb)
        if sims is None:
            return boost
        order = sorted(range(len(tids)), key=lambda i: (-float(sims[i]), tids[i]))[:self.topic_k]
        mapping = self._topic_events()
        inferred = defaultdict(float)
        for idx in order:
            tid = tids[idx]
            sim = max(0.0, float(sims[idx]))
            if sim <= 0:
                continue
            for eid in mapping.get(tid, ()):
                if eid in events:
                    inferred[eid] = max(inferred.get(eid, 0.0), sim)
        if self.topic_bonus:
            for eid, sim in inferred.items():
                boost[eid] = self.topic_bonus * sim
        return boost

    def _lexical(self, query_answers, allowed):
        records = {}
        answers = query_answers or {}
        matches = list(answers.get("full_matches") or ()) + list(answers.get("partial_matches") or ())
        for match in matches:
            if match.get("matched_keys", 0) < 1:
                continue
            eid = match.get("value_id")
            event = self.graph.episode_events.get(eid)
            if event is None or (allowed is not None and event.origin not in allowed):
                continue
            stats = (match.get("matched_keys", 0), match.get("coverage", 0.0),
                     match.get("total_keys", 0))
            previous = records.get(eid)
            if previous is None or stats > previous:
                records[eid] = stats
        ordered = sorted(records, key=lambda eid: (-records[eid][0], -records[eid][1],
                                                   -records[eid][2], eid))
        return {eid: rank for rank, eid in enumerate(ordered, 1)}

    def _dense(self, question_emb, allowed):
        events = []
        vectors = []
        for eid in sorted(self.graph.episode_events):
            event = self.graph.episode_events[eid]
            if allowed is not None and event.origin not in allowed:
                continue
            if getattr(event, "embedding", None) is None:
                continue
            events.append(eid)
            vectors.append(event.embedding)
        if not events or question_emb is None:
            return {}, {}
        scores = self._cosine_rows(np.vstack(vectors), question_emb)
        if scores is None or not np.isfinite(scores).all():
            return {}, {}
        boost = self._topic_boost(question_emb, set(events))
        adjusted = {eid: float(score) + boost.get(eid, 0.0)
                    for eid, score in zip(events, scores)}
        limit = self.k_dense if self.k_dense is not None else min(len(events), max(self.k1 * 2, 60))
        ordered = sorted(events, key=lambda eid: (-adjusted[eid], eid))[:limit]
        return {eid: rank for rank, eid in enumerate(ordered, 1)}, adjusted

    def _diffusion_index(self, allowed):
        event_to_nodes = defaultdict(list)
        node_to_events = defaultdict(list)
        topic_events = self._topic_events()
        topics_of = defaultdict(set)
        for tid, events in topic_events.items():
            for eid in events:
                if eid in self.graph.episode_events:
                    topics_of[eid].add(tid)
        for eid in sorted(self.graph.episode_events):
            event = self.graph.episode_events[eid]
            if allowed is not None and event.origin not in allowed:
                continue
            nodes = [("k", key) for key in sorted(self.graph.event_to_keys.get(eid, ()))]
            nodes += [("t", tid) for tid in sorted(topics_of.get(eid, ()))]
            for node in nodes:
                event_to_nodes[eid].append(node)
                node_to_events[node].append(eid)
        degrees = {node: len(values) for node, values in node_to_events.items()}
        return event_to_nodes, node_to_events, degrees

    def _ppr(self, rank_lex, rank_dense, dense_scores, allowed):
        seeds = set(sorted(rank_lex, key=lambda e: rank_lex[e])[:self.ppr_seed])
        seeds.update(sorted(rank_dense, key=lambda e: rank_dense[e])[:self.ppr_seed])
        if not seeds:
            return {}
        seed_scores = {}
        for eid in seeds:
            score = 0.0
            if eid in rank_lex:
                score += self.w_lex / (60.0 + rank_lex[eid])
            if eid in rank_dense:
                score += self.w_dense / (60.0 + rank_dense[eid])
            if score <= 0:
                score = max(0.0, dense_scores.get(eid, 0.0))
            seed_scores[eid] = score
        total = sum(seed_scores.values())
        if total <= 0:
            seed_scores = {eid: 1.0 for eid in seeds}
            total = float(len(seeds))
        p0 = {eid: value / total for eid, value in seed_scores.items()}
        event_to_nodes, node_to_events, degrees = self._diffusion_index(allowed)
        node_weights = {node: 1.0 / math.log(math.e + degree) for node, degree in degrees.items()}
        current = dict(p0)
        for _ in range(self.ppr_rounds):
            pushed = defaultdict(float)
            for eid, weight in current.items():
                nodes = event_to_nodes.get(eid, ())
                if not nodes:
                    continue
                total_weight = sum(node_weights[node] for node in nodes)
                if total_weight <= 0:
                    continue
                for node in nodes:
                    share = weight * node_weights[node] / total_weight
                    for target in node_to_events[node]:
                        pushed[target] += share / degrees[node]
            current = {eid: self.alpha * p0.get(eid, 0.0) + (1.0 - self.alpha) * pushed.get(eid, 0.0)
                       for eid in set(pushed) | set(p0)}
        ordered = sorted(current, key=lambda eid: (-current[eid], eid))[:self.k_ppr]
        return {eid: rank for rank, eid in enumerate(ordered, 1) if current[eid] > 0 or eid in p0}

    def candidates(self, question_emb, query_answers, question_keys=None, allowed_origins=None):
        allowed = None if allowed_origins is None else set(allowed_origins)
        rank_lex = self._lexical(query_answers, allowed)
        rank_dense, dense_scores = self._dense(question_emb, allowed)
        rank_ppr = self._ppr(rank_lex, rank_dense, dense_scores, allowed) if self.enable_ppr else {}
        pool = set(rank_lex) | set(rank_dense) | set(rank_ppr)
        if not pool:
            return None
        scored = []
        for eid in pool:
            score = 0.0
            if eid in rank_lex:
                score += self.w_lex / (60.0 + rank_lex[eid])
            if eid in rank_dense:
                score += self.w_dense / (60.0 + rank_dense[eid])
            if eid in rank_ppr:
                score += self.w_ppr / (60.0 + rank_ppr[eid])
            scored.append((-score, eid))
        scored.sort()
        selected = [eid for _, eid in scored[:self.k1]]
        ids, texts, embs = [], [], []
        for eid in selected:
            event = self.graph.episode_events[eid]
            ids.append(eid)
            texts.append(f"{eid}:{event.text}")
            embs.append(event.embedding)
        return ids, texts, embs
