# CueHop

> This repository contains the code for the paper
> **"Memory is Reconstructed, Not Retrieved: Graph Memory for LLM Agents"** ([arXiv:2606.06036](https://arxiv.org/abs/2606.06036)).

A retrieval-augmented question-answering system that builds a **graph-structured
episodic memory** from long multi-session dialogues and answers questions through an
**LLM tool-calling reasoning loop**. The system is evaluated on the **LoCoMo** and
**LongMemEval (LM)** benchmarks.

The pipeline has two phases:

**Phase 1 — Build the graph memory** (once per conversation sample):

- **rewrite** — rewrite each dialogue turn into a self-contained sentence: resolve pronouns to explicit entities, convert relative times to absolute `YYYY-MM-DD` dates, attach a topic tag, and extract topics and person-level facts.
- **extract_keyword** — extract salient keywords for each rewritten sentence.
- **store** — build the in-memory graph from the above: key nodes, episode / topic / personal events, and the links between them.

**Phase 2 — Answer questions** (per question):

- **answer** — run a tool-calling reasoning loop (keyword / topic / personal / temporal / context tools) to produce a short final answer.

---

## 1. Repository Structure

```
run.py                    # main entry point
model_config.yaml         # Chat, Judge, and local embedding selections
common/
    config.py             # CLI args, models, paths
    utils.py              # JSON + similarity helpers
    logging_utils.py      # per-sample logging
memory/
    system.py             # in-memory graph store
    controller.py         # graph query tools
llm/
    controller.py         # LLM tool-calling wrapper
    rag_utils.py          # local Sentence Transformers encoder
agent/
    agent.py              # pipeline orchestration
    tools.py              # tool schemas + dispatch
prompts/
    prompts.py            # all LLM prompts
    schema.py             # output JSON validators
data/
    get_data.py           # load benchmark dataset
    embed_rewrite.py      # build embedding files
    dataset_locomo.json   # LoCoMo benchmark data
    dataset_LM.json       # LongMemEval benchmark data
eval/
    judge.py              # LLM-as-judge scorer
    evaluation.py         # F1 / EM helpers
    evaluate_reasoning.py # eval entry (F1 + judge)
```

---

## 2. Installation

Python 3.9+. The LongMemEval dataset (`data/dataset_LM.json`) is stored with **Git LFS**,
so install Git LFS *before* cloning, otherwise that file arrives as a small pointer stub.

```bash
# install Git LFS once: https://git-lfs.com   (e.g. `apt install git-lfs` / `brew install git-lfs`)
git lfs install
git clone https://github.com/zhugaofeng1027/CueHop.git
cd CueHop

pip install -r requirements.txt
```

> `torch` is used for local embedding inference; a CPU build is
> sufficient. `nltk` is required only by the `eval/` scripts.

---

## 3. Configuration

Edit `model_config.yaml` in the repository root to select all three models:

```yaml
chat: DeepSeek-V4.1-Flash
judge: gpt-6.2-sol
embedding: embedding
```

`chat` and `judge` must match IDs in `api_key.yaml` → `qianfan.models`. Chat and
Judge use the OpenAI-compatible `qianfan.base_url` and `qianfan.apiKey` from that
file. For a fresh checkout, create `api_key.yaml` with this structure:

```yaml
qianfan:
  base_url: https://your-provider.example/v1
  apiKey: your-api-key
  models:
    - id: DeepSeek-V4.1-Flash
    - id: gpt-6.2-sol
```

`api_key.yaml` and model weights in `embedding/` are git-ignored. `embedding`
points to a local Sentence Transformers model directory (with `modules.json` and
weights). Use `embedding` if the files are directly there, or
`embedding/<model-directory>` if you keep several models. Embedding runs locally
and does not use an API key. Model selections are read when starting a new run.

---

## 4. Data Layout

The two benchmarks shipped in `data/` come from:

- **LoCoMo** (`dataset_locomo.json`) — Maharana et al., *Evaluating Very Long-Term
  Conversational Memory of LLM Agents*, ACL 2024. [arXiv:2402.17753](https://arxiv.org/abs/2402.17753)
- **LongMemEval** (`dataset_LM.json`) — Wu et al., *LongMemEval: Benchmarking Chat
  Assistants on Long-Term Interactive Memory*, ICLR 2025. [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)

Place the benchmark file at `data/dataset_<name>.json`. Generated intermediate
artifacts and results are written under per-dataset subfolders:

```
data/<dataset>/rewrite_<text_tag>/<sample_id>_rewrite.json
data/<dataset>/keyword_<text_tag>/<sample_id>_keyword.json
data/<dataset>/embedding/<vector_tag>/<sample_id>_embedding.pkl
data/<dataset>/graph/<vector_tag>/<sample_id>_graph.pkl
result/<dataset>/<sample_id>_result_<vector_tag>_<file>.jsonl
```

After building the graph, the run writes a local pickle snapshot before answering
questions. Use `MemorySystem.load(path)` to reload a snapshot you generated yourself;
never load an untrusted pickle. The run also writes a `_result_*.jsonl` predictions file
(one JSON line per question: gold answer, prediction, category, evidence labels,
retrieved support). A stage is **skipped if its output file already exists**, so
generation runs once and subsequent runs reuse the cached `rewrite` / `keyword` /
`embedding` files. Tags include the selected Chat model (and optional Rewrite
override), and the vector tag also includes the Embedding model directory. Pick a
new directory name if replacing embedding weights to avoid reusing stale vectors
and predictions.

---

## 5. Usage

The single entry point is `run.py`, invoked from the repository root.

### 5.1 Arguments

| Argument | Meaning | Default |
| --- | --- | --- |
| `--data` | dataset name (`locomo` / `LM`) | `locomo` |
| `--model` | override Chat with an ID from `api_key.yaml` | `model_config.yaml` → `chat` |
| `--re_model` | override rewrite/retrieval with an ID from `api_key.yaml` | selected Chat model |
| `--file` | run/experiment tag appended to result filenames | `0` |
| `--sample` | (LoCoMo) run a single sample id, e.g. `42`; omit to run all | `None` |
| `--ca` | (LM) category index: `0`=multi-session, `1`=single-session-user, `2`=temporal-reasoning | `1` |
| `--lm_batch` | (LM) sessions merged per rewrite call (`1` recommended) | `1` |

### 5.2 LoCoMo

```bash
# all conversations
python run.py --data locomo --file myrun

# a single conversation
python run.py --data locomo --file myrun --sample 42
```

### 5.3 LongMemEval (LM)

`--ca` selects the question category (one run per category):

```bash
python run.py --data LM --file myrun --ca 0 --lm_batch 10   # multi-session
python run.py --data LM --file myrun --ca 1 --lm_batch 10   # single-session-user
python run.py --data LM --file myrun --ca 2 --lm_batch 10   # temporal-reasoning
```

`--lm_batch` controls rewrite granularity. `--lm_batch 1` (default) rewrites one
session per LLM call and produces per-session records compatible with all downstream
readers. Values `>1` merge multiple sessions per call (range-keyed records, handled by
the robust readers and the origin-prefixed graph store).

Each question is answered concurrently (10 worker threads); predictions stream to the
`result/<dataset>/` files and runs are resumable (already-answered questions are
skipped on restart).

---

## 6. Evaluation

```bash
# F1 + LLM-as-judge accuracy
python eval/evaluate_reasoning.py --data locomo --file myrun --allfile
```

The LLM judge (`eval/judge.py`) grades a prediction `CORRECT`/`WRONG` against the gold
answer with the `judge` model in `model_config.yaml`. Keep the Chat and Embedding
selections (and any `--model` or `--re_model` overrides) the same as the prediction
run so evaluation can find the results. The judge output filename includes the
Judge model ID.

---

## 7. Notes

- The pipeline is **cache-based**: delete the corresponding `rewrite` / `keyword` /
  `embedding` files to force regeneration of a sample.
- Per-sample reasoning traces are logged under `log/<dataset>/`.
- Tool inventory (7 tools): `edges_by_tag`, `query_conversation_time`,
  `query_event_keywords`, `query_event_context`, `query_personal_information`,
  `query_personal_aspect`, `query_topic_events`.

## 8. Phase 1: 191-question diagnostic pack

`mini-v1-191` is the default Phase 1 pack and gives both methods the same history
and question. It keeps the original question IDs and histories, but excludes all
14 LoCoMo `category=5` adversarial questions from the retired 205-question pack.
Use this fixed pack for subsequent experiments; do not compare directly against
the old 205-question totals.

| Slice | Questions | History used |
| --- | ---: | --- |
| LoCoMo | 51 | One `conv-30` conversation; categories 1, 2, and 4 only |
| LongMemEval-S | 80 | Six types; annotated evidence plus seeded distractors; both speaker roles and 7 original `_abs` cases retained |
| LoCoMo-Plus | 60 | 15 per relation type; timed cue inserted among three fixed `conv-30` sessions; trigger stays out of indexed history |

This is an evidence-assisted diagnostic slice for error analysis, not an official
full-history benchmark. Do not compare its scores with official leaderboard
numbers. The minimal RAG baseline indexes dated individual turns with the same
local embedding model, retrieves the top 8 by cosine similarity, and makes one
Chat call per question. Scoring uses the configured Judge (one blinded, paired
request per question). LoCoMo-Plus is
judged on cue use, not reference-answer match.

```bash
# Download and verify the pinned sources, then write the fixed manifest (no API calls).
.venv/bin/python -m benchmarks.mini prepare

# Three-case integration smoke (one fixed question per benchmark), then score it.
.venv/bin/python -m benchmarks.mini run --limit 1 --run-name smoke
.venv/bin/python -m benchmarks.mini compare --limit 1 --run-name smoke

# Regenerate the saved 191-question baseline summary and error sheet (no API calls).
.venv/bin/python -m benchmarks.mini report --run-name baseline

# A new full experiment (paid).
.venv/bin/python -m benchmarks.mini run --run-name experiment-v1
.venv/bin/python -m benchmarks.mini compare --run-name experiment-v1
```

Use `--split locomo|longmemeval|locomo-plus` or `--limit N` for a smaller iteration;
use the same selection and run name to resume or score. Use a new run name for
v1/v2 experiments. `--method cuehop|rag` runs only one arm; `compare` requires
both. Predictions and scores resume by question ID. Graphs and session extractions
are cached across run names for the same models. Cold start is not instant: with
the existing LoCoMo graph, about 774 rewrite/keyword calls are needed before
answering, excluding retries. For a change to graph construction, pass a new
`--cache-name` and `--fresh-locomo` consistently for the run and comparison.

Results are under `result/mini-v1-191/<run-name>/`: `run.json` pins settings and IDs,
`summary.json` reports accuracy and paired outcomes per benchmark, and `errors.tsv`
joins the predictions, Judge reasons, and evidence identifiers. Start with
`rag_only` (what the simpler baseline recovered), then `both_wrong`. Evidence
hit is a clue, not proof of retrieval failure: CueHop's logged evidence is what
the model cited, whereas RAG's is what it retrieved.

The [191-question baseline report](benchmarks/report_mini_v1_191.md) was computed
from the original saved predictions and scores without invoking models again.
The old `result/mini-v1/` is retained for provenance and cache reuse only.
