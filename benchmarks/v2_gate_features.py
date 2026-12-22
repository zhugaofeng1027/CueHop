"""B step 1: extract pre-answer features and audit saved outcomes without inference."""

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from statistics import median, quantiles

from benchmarks.inference_trace import turn_ids
from benchmarks.mini import PACK, ROOT, Runner, agent_dataset, records, write_json
from benchmarks.mini_data import LEGACY_PACK, fingerprint


ARMS = ('new_baseline', 'probe2_local_rank')
OUTCOMES = {(1, 0): 'regressed', (0, 1): 'fixed', (1, 1): 'both_correct', (0, 0): 'both_wrong'}


def block_network(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:
        raise RuntimeError(f'Network disabled for offline analysis: {event}')


def keyword_reply(trace):
    from common.utils import extract_json_from_content

    prefix = trace['calls'][:trace['rounds'][0]['llm_call_index']]
    for call in prefix:
        if not call['input'][0]['content'].startswith('You are a keyword extractor.'):
            break
        try:
            text = call['response'][0]['content']
            try:
                reply = json.loads(text)
            except json.JSONDecodeError:
                reply = extract_json_from_content(text)
        except (ValueError, TypeError, IndexError, KeyError):
            continue
        if isinstance(reply, dict) and isinstance(reply.get('keywords'), list):
            return reply
    raise ValueError(f'No saved keyword reply for {trace["id"]}')


def replay_features(case, graph, vector, keywords, speakers=()):
    """Reuse actual candidate construction; intercept rankers and stop before answering."""
    import numpy as np
    from agent.agent import Agent
    from common import config
    from common.utils import topk_answers_by_similarity
    from memory.controller import MemoryController

    features = dict(fine_pool=None, fine_top_dot=None, fine_cutoff_gap=None, tag_max=None)

    class Capture(Agent):
        def extract_question_keys(self, question):
            return keywords

        def select_finegrained_sentence(self, question, emb, texts, ids, embs):
            ranked, scores, vectors, selected = topk_answers_by_similarity(
                emb, np.vstack(embs), ids, k=len(ids), answer_texts=texts)
            k = config.K2
            if features['fine_pool'] is None:
                features.update(fine_pool=len(ids), fine_top_dot=scores[0],
                                fine_cutoff_gap=scores[k - 1] - scores[k] if len(scores) > k else None)
            return ranked[:k], vectors[:k], selected[:k]

        def select_finegrained_sentence_sort(self, question, emb, texts, ids, embs):
            if len(ids) <= config.K2:
                return [], [], []
            return self.select_finegrained_sentence(question, emb, texts, ids, embs)

        def select_key_tag(self, question, keys, queried):
            features['tag_max'] = max((len(graph.get_tag_list(k['id'])) for k in keys['keywords']), default=0)
            return [], [], []  # tag fan-out is available before tag scoring; no tag scoring needed

        def _chat_with_tools(self, prompt, payload, category, **kwargs):
            features['local_sentence_texts'] = payload.get('key_sentences', payload.get('similar_sentence', []))
            return '', []

    dataset = agent_dataset(case)
    agent = Capture(None, graph, MemoryController(graph, dataset=dataset), dataset=dataset, keep_assistant_turns=True)
    anchor = case.get('question_date', '').split(' ')[0].replace('/', '-')
    question = f'Current date: {anchor}. {case["question"]}' if case['dataset'] == 'locomo-plus' else case['question']
    agent.answer_question(question, case['category'], vector, lm_current_date=anchor or None)
    return features


def evidence_count(case, entries):
    ids = set(turn_ids(entries))
    if case['dataset'] == 'longmemeval':
        ids = {i.split(':')[0] for i in ids}
    return len(ids.intersection(case['evidence']))


def observed(case, trace, prediction, score):
    first = trace['rounds'][0]['evidence_texts']
    sentences = first.get('key_sentences', first.get('similar_sentence', []))
    return dict(first_sentence_n=len(sentences), first_sentence_gold=evidence_count(case, sentences),
                first_tag_gold=evidence_count(case, first.get('key_tag_sentences', [])),
                first_gold=evidence_count(case, first),
                support_hit=score['evidence_hit'], score=score['score'], reason=score['reason'],
                prediction=prediction['prediction'], steps=trace['n_steps'], tokens=trace['total_tokens']), [
                    item['text'] for item in sentences]


def first_request(trace):
    return trace['calls'][trace['rounds'][0]['llm_call_index']]['input']


def summarize(rows, route):
    result = {}
    for split in ('all', 'locomo', 'longmemeval', 'locomo-plus'):
        subset = [r for r in rows if split == 'all' or r['dataset'] == split]
        fallback = [r for r in subset if route(r)]
        picked = [(r, r['baseline'] if route(r) else r['probe']) for r in subset]
        totals = Counter(r['outcome'] for r in fallback)
        result[split] = dict(n=len(subset), n_excluding_exact_answer_flips=sum(not r['label_noise'] for r in subset),
                             fallback=len(fallback), fallback_outcomes=dict(sorted(totals.items())),
                             clean_regressions_routed=sum(r['outcome'] == 'regressed' and not r['label_noise']
                                                          for r in fallback),
                             saved_score=sum(p['score'] for _, p in picked),
                             excluding_exact_answer_flips=sum(p['score'] for r, p in picked if not r['label_noise']),
                             avg_saved_arm_tokens=round(sum(p['tokens'] for _, p in picked) / len(picked), 1))
    return result


def diagnostics(rows):
    groups = defaultdict(list)
    for r in rows:
        for dataset in ('all', r['dataset']):
            groups[f'{dataset}/{r["outcome"]}'].append(r)
    result = {}
    for key, group in sorted(groups.items()):
        distributions = {}
        for arm in ('baseline', 'probe'):
            features = [r[f'{arm}_features'] for r in group]
            for feature in ('fine_pool', 'fine_top_dot', 'fine_cutoff_gap', 'tag_max'):
                values = [f[feature] for f in features if f[feature] is not None]
                distributions[f'{arm}_{feature}'] = dict(n=len(values), median=median(values) if values else None)
        result[key] = dict(
            n=len(group), exact_answer_flips=sum(r['label_noise'] for r in group),
            keyword_reply_changed=sum(r['baseline_keys'] != r['probe_keys'] for r in group),
            first_request_messages_identical=sum(r['first_request_messages_identical'] for r in group),
            first_sentence_gold_lost=sum(r['baseline']['first_sentence_gold'] > r['probe']['first_sentence_gold']
                                         for r in group),
            same_baseline_keys_sentence_gold_lost=sum(
                r['baseline']['first_sentence_gold'] > r['baseline_features']['local_sentence_gold'] for r in group),
            first_gold_hit_to_miss=sum(r['baseline']['first_gold'] > 0 and r['probe']['first_gold'] == 0 for r in group),
            first_gold_reduced=sum(r['baseline']['first_gold'] > r['probe']['first_gold'] for r in group),
            support_hit_to_miss=sum(r['baseline']['support_hit'] is True and r['probe']['support_hit'] is False
                                    for r in group),
            **distributions,
        )
    return result


def main():
    import sys

    sys.addaudithook(block_network)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    root = ROOT / 'result' / PACK
    pack = json.loads((root / 'pack.json').read_text())
    cases = {c['id']: c for c in pack['cases']}
    if len(pack['cases']) != 191 or Counter(c['dataset'] for c in cases.values()) != {
        'locomo': 51, 'longmemeval': 80, 'locomo-plus': 60,
    }:
        raise ValueError('Expected the fixed 191-case pack')
    pack_hash = fingerprint(pack)
    inputs = {}
    arms = {}
    metadata = {}
    for arm in ARMS:
        directory = root / arm
        manifest = (directory / 'run.json').read_bytes()
        meta = metadata[arm] = json.loads(manifest)
        if meta['pack_hash'] != pack_hash or meta['cases'] != list(cases) or not meta['readonly_graphs']:
            raise ValueError(f'Run metadata mismatch: {arm}')
        arms[arm] = {}
        inputs[f'{arm}/run.json'] = hashlib.sha256(manifest).hexdigest()
        for name in ('predictions', 'scores', 'traces'):
            path = directory / f'{name}.jsonl'
            inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            arms[arm][name] = records(path)
            if arms[arm][name].keys() != cases.keys():
                raise ValueError(f'Case coverage mismatch: {path}')

    from common import config

    baseline_meta, probe_meta = (metadata[arm] for arm in ARMS)
    for field in ('chat', 'rewrite', 'judge', 'embedding'):
        if baseline_meta[field] != probe_meta[field]:
            raise ValueError(f'Frozen arm settings differ: {field}')
    if (baseline_meta['chat'], baseline_meta['rewrite'], ROOT / baseline_meta['embedding']) != (
        config.MODEL, config.RE_MODEL, config.EMBEDDING_PATH,
    ):
        raise ValueError('Local replay settings differ from the frozen runs')
    runner = Runner(ROOT / 'result' / LEGACY_PACK / 'cache', 1)
    by_history = defaultdict(list)
    for c in cases.values():
        by_history[c['history']].append(c)
    snapshots = {}
    for hid, group in by_history.items():
        path = runner.saved_graph(hid, pack['histories'][hid], agent_dataset(group[0]))
        stat = path.stat()
        snapshots[hid] = [str(path.relative_to(ROOT)), stat.st_size, stat.st_mtime_ns]
    graph_hash = fingerprint(snapshots)
    if baseline_meta['graph_snapshots'] != graph_hash:
        raise ValueError('Saved graph snapshot fingerprint differs from new_baseline')
    print(f'Encoding {len(cases)} queries using the saved local model', flush=True)
    vectors = dict(zip(cases, runner.encode([c['query'] for c in cases.values()], 'query')))
    output = {}
    for hid, group in by_history.items():
        graph = runner.graph(hid, pack['histories'][hid], agent_dataset(group[0]), None, read_only=True)
        for case in group:
            cid = case['id']
            row = {key: case.get(key) for key in ('id', 'dataset', 'category', 'history', 'question', 'answer', 'cue', 'evidence')}
            for arm, prefix in zip(ARMS, ('baseline', 'probe')):
                data = arms[arm]
                trace, pred, scores = (data[k][cid] for k in ('traces', 'predictions', 'scores'))
                if (trace['prediction'], trace['support']) != (pred['prediction'], pred['support']):
                    raise ValueError(f'Trace/prediction disagreement: {arm}/{cid}')
                result, sentences = observed(case, trace, pred, scores['cuehop'])
                keys = keyword_reply(trace)
                row[prefix] = result
                row[f'{prefix}_keys'] = keys
                feat = replay_features(case, graph, vectors[cid], keys)
                replayed = feat.pop('local_sentence_texts')
                feat['sentence_replay_matches'] = replayed == sentences
                feat['local_sentence_gold'] = evidence_count(case, replayed)
                row[f'{prefix}_features'] = feat
            b, p = row['baseline'], row['probe']
            row['outcome'] = OUTCOMES[b['score'], p['score']]
            row['label_noise'] = b['score'] != p['score'] and b['prediction'].strip() == p['prediction'].strip()
            row['shared_rag_score_changed'] = len({arms[arm]['scores'][cid]['rag']['score'] for arm in ARMS}) > 1
            baseline_request, probe_request = (first_request(arms[arm]['traces'][cid]) for arm in ARMS)
            row['first_request_messages_identical'] = baseline_request == probe_request
            output[cid] = row
    rows = [output[cid] for cid in cases]
    if Counter(r['outcome'] for r in rows) != dict(regressed=17, fixed=7, both_correct=134, both_wrong=33):
        raise ValueError('Unexpected outcome totals for the frozen runs')
    mismatches = [r['id'] for r in rows if not r['probe_features']['sentence_replay_matches']]
    if mismatches:
        raise ValueError(f'Local sentence replay differs from the saved probe for {len(mismatches)} cases: {mismatches[:5]}')

    def structural(r, arm='baseline'):
        f = r[f'{arm}_features']
        return (f['fine_pool'] or 0) > config.K2 or (f['tag_max'] or 0) > config.TAG_MAX

    report = dict(pack_hash=pack_hash, graph_snapshot_fingerprint=graph_hash, graph_count=len(snapshots),
                  saved_input_sha256=inputs, exact_answer_score_flips=[r['id'] for r in rows if r['label_noise']],
                  shared_rag_score_flips=[r['id'] for r in rows if r['shared_rag_score_changed']],
                  probe_sentence_replay_matches=len(rows),
                  structural_thresholds=dict(fine_pool_gt=config.K2, tag_max_gt=config.TAG_MAX),
                  structural_route_disagreements=sum(structural(r) != structural(r, 'probe') for r in rows),
                  diagnostics=diagnostics(rows),
                  routes={name: summarize(rows, rule) for name, rule in (
                      ('all_baseline', lambda r: True), ('all_probe', lambda r: False),
                      ('structural', structural),
                      ('plus_baseline', lambda r: r['dataset'] == 'locomo-plus'),
                      ('plus_or_structural', lambda r: r['dataset'] == 'locomo-plus' or structural(r)),
                  )})
    dest = root / 'v2_gate_features'
    dest.mkdir(exist_ok=True)
    with (dest / 'features.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (dest / 'flips.tsv').open('w', encoding='utf-8', newline='') as stream:
        keys = ['id', 'dataset', 'category', 'outcome', 'label_noise', 'shared_rag_score_changed',
                'first_request_messages_identical', 'structural_fallback', 'question', 'answer', 'cue']
        fields = ('first_sentence_gold', 'first_tag_gold', 'first_gold', 'support_hit', 'steps', 'prediction', 'reason')
        writer = csv.writer(stream, delimiter='\t')
        feature_fields = ('fine_pool', 'fine_top_dot', 'fine_cutoff_gap', 'tag_max', 'local_sentence_gold')
        writer.writerow(keys + [f'{arm}_{key}' for arm in ('baseline', 'probe') for key in fields + feature_fields])
        for r in rows:
            if r['outcome'] in ('regressed', 'fixed'):
                writer.writerow([structural(r) if k == 'structural_fallback' else r[k] for k in keys] +
                                [value for arm in ('baseline', 'probe')
                                 for value in ([r[arm][key] for key in fields] +
                                               [r[f'{arm}_features'][key] for key in feature_fields])])
    write_json(dest / 'summary.json', report)
    print(json.dumps(report['routes'], indent=2), flush=True)


if __name__ == '__main__':
    main()
