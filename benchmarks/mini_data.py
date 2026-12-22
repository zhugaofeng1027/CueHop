"""Pinned sources and deterministic Phase 1 diagnostic slices."""

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PACK = "mini-v1-191"
# The legacy pack had 14 extra LoCoMo adversarial cases; histories are unchanged.
LEGACY_PACK = "mini-v1"
SEED = "cuehop-phase1-2026-v1"
SPLITS = ("locomo", "longmemeval", "locomo-plus")
LM_REVISION = "2ec2a557f339b6c0369619b1ed5793734cc87533"
PLUS_REVISION = "059f4e3d38f7f1f96765e8e2cb7de3097551bffb"
SOURCES = {
    "locomo": (None, "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"),
    "longmemeval": (
        f"https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/{LM_REVISION}/longmemeval_s?download=true",
        "08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894",
    ),
    "locomo-plus": (
        f"https://raw.githubusercontent.com/xjtuleeyf/Locomo-Plus/{PLUS_REVISION}/data/locomo_plus.json",
        "af2fc6e5e0e88735e28d8dd1ef474b718861a73beb21779809e3b9e1a4fe3d23",
    ),
}
LOC_CAP = {1: 8, 2: 16, 4: 27}
LM_CAP = {
    "multi-session": 14, "temporal-reasoning": 14, "knowledge-update": 13,
    "single-session-user": 13, "single-session-assistant": 13, "single-session-preference": 13,
}
PLUS_CAP = dict.fromkeys(("causal", "state", "goal", "value"), 15)


def fingerprint(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def data_source(name, cache, supplied=None):
    url, expected = SOURCES[name]
    path = supplied or (ROOT / "data/dataset_locomo.json" if url is None else cache / f"{name}.json")
    if not path.exists() and url and supplied is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                with urlopen(url, timeout=90) as response:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        digest.update(chunk)
                        stream.write(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Unexpected checksum from {name} download")
                stream.close()
                tmp.replace(path)
            finally:
                if tmp.exists():
                    tmp.unlink()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {name}: {path}")
    return json.loads(raw)


def stratified(rows, quotas, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    picked = []
    for category, count in quotas.items():
        ranked = sorted(groups[category], key=lambda row: fingerprint(SEED, key, row["id"]))
        if len(ranked) < count:
            raise ValueError(f"{key}: only {len(ranked)} rows for {category}; need {count}")
        picked.extend(ranked[:count])
    return sorted(picked, key=lambda row: row["id"])


def loc_sessions(conversation):
    keys = sorted((k for k in conversation if re.fullmatch(r"session_\d+", k)),
                  key=lambda k: int(k.split("_")[1]))
    sessions = []
    for k in keys:
        turns = []
        for raw in conversation[k]:
            text = raw["text"].strip()
            if raw.get("blip_caption") is not None:
                text += " and shared " + raw["blip_caption"]
            if text:
                turns.append({"id": raw["dia_id"], "speaker": raw["speaker"], "text": text})
        sessions.append({"date": conversation[k + "_date_time"], "turns": turns})
    return sessions


def renumber(sessions):
    return [{**session, "turns": [{**turn, "id": f"D{i}:{j}"}
                                  for j, turn in enumerate(session["turns"], 1)]}
            for i, session in enumerate(sessions, 1)]


def build(cache, lm_source=None, plus_source=None):
    conv = next(row for row in data_source("locomo", cache) if row["sample_id"] == "conv-30")
    history = loc_sessions(conv["conversation"])
    histories = {"conv-30": history}
    loc = []
    for i, qa in enumerate(conv["qa"], 1):
        qid, question, category = f"conv-30:{i:03}", qa["question"], qa["category"]
        if category not in LOC_CAP:
            continue
        if category == 1:
            question += " No extra explanations."
        loc.append(dict(id=qid, dataset="locomo", history="conv-30", category=category,
                        question=question, query=qa["question"], answer=qa.get("answer"), evidence=qa.get("evidence", [])))

    raw_lm = data_source("longmemeval", cache, lm_source)
    lm = stratified([dict(id=r["question_id"], category=r["question_type"], raw=r) for r in raw_lm],
                    LM_CAP, "longmemeval")
    for case in lm:
        row = case.pop("raw")
        gold = set(row["answer_session_ids"])
        sessions = list(zip(row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"]))
        if len(sessions) != max(map(len, (row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"]))):
            raise ValueError(f"Unaligned LongMemEval history for {case['id']}")
        relevant = [i for i, (sid, _, _) in enumerate(sessions) if sid in gold]
        if not relevant or {sessions[i][0] for i in relevant} != gold:
            raise ValueError(f"Missing annotated history for {case['id']}")
        noise = sorted((i for i in range(len(sessions)) if i not in relevant),
                       key=lambda i: fingerprint(SEED, case["id"], i))
        # Gold-assisted short history. Labels are never in the model input.
        kept = sorted(relevant + noise[:max(0, 4 - len(relevant))])
        hid = f"lm-{case['id']}"
        histories[hid] = renumber([
            dict(date=sessions[i][1], turns=[dict(speaker=t["role"], text=t["content"])
                 for t in sessions[i][2] if t["content"].strip()]) for i in kept
        ])
        case.update(dataset="longmemeval", history=hid, question=row["question"], query=row["question"],
                    answer=row["answer"], question_date=row["question_date"],
                    evidence=[f"D{j}" for j, i in enumerate(kept, 1) if i in relevant])

    raw_plus = data_source("locomo-plus", cache, plus_source)
    plus = stratified([dict(id=f"plus:{i:03}", category=r["relation_type"], raw=r)
                       for i, r in enumerate(raw_plus, 1)], PLUS_CAP, "locomo-plus")
    speakers = {"A": conv["conversation"]["speaker_a"], "B": conv["conversation"]["speaker_b"]}
    date_format = "%I:%M %p on %d %B, %Y"
    query_date = datetime.strptime(history[-1]["date"], date_format) + timedelta(days=7)
    # Stable chronology and fixed distractor content allow reuse of matching rewrites.
    background = renumber([history[i] for i in (0, len(history) // 2, len(history) - 1)])
    for case in plus:
        row = case.pop("raw")
        cue = [dict(speaker=speakers[a], text=text.strip()) for a, text in
               re.findall(r"(?m)^([AB]):\s*([^\n]+)", row["cue_dialogue"])]
        trigger = [f"{speakers[a]}: {text.strip()}" for a, text in
                   re.findall(r"(?m)^([AB]):\s*([^\n]+)", row["trigger_query"])]
        if not cue or not trigger:
            raise ValueError(f"Cannot parse cue or trigger for {case['id']}")
        cue_date = query_date - timedelta(days=gap_days(row["time_gap"]))
        hid = case["id"]
        stitched = sorted(background + [dict(date=cue_date.strftime(date_format), turns=cue)],
                          key=lambda session: datetime.strptime(session["date"], date_format))
        histories[hid] = renumber(stitched)
        cue_ids = next([t["id"] for t in session["turns"]] for original, session in zip(stitched, histories[hid])
                       if original["turns"] is cue)
        query = "\n".join(trigger)
        next_speaker = speakers["B"] if trigger[-1].startswith(speakers["A"] + ":") else speakers["A"]
        case.update(dataset="locomo-plus", history=hid, query=query,
                    question=f"Continue this dialogue naturally as {next_speaker}, using relevant past context.\n{query}",
                    question_date=query_date.strftime("%Y-%m-%d"), answer=None, time_gap=row["time_gap"],
                    evidence=cue_ids,
                    cue="\n".join(f"{t['speaker']}: {t['text']}" for t in cue))

    cases = stratified(loc, LOC_CAP, "locomo") + lm + plus
    return dict(pack=PACK, seed=SEED, sources={k: v[1] for k, v in SOURCES.items()},
                cases=cases, histories=histories)


def gap_days(text):
    words = "one two three four five six seven eight nine ten eleven twelve".split()
    match = re.search(r"\b(\d+|a|an|" + "|".join(words) + r")\s+(day|week|month|year)s?\b", text.lower())
    if match is None:
        raise ValueError(f"Unsupported LoCoMo-Plus time gap: {text!r}")
    number, unit = match.groups()
    n = int(number) if number.isdigit() else (1 if number in ("a", "an") else words.index(number) + 1)
    return n * dict(day=1, week=7, month=30, year=365)[unit]
