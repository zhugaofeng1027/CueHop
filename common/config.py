import os
import argparse

from common.model_settings import artifact_tags, load_provider, load_selection, require_model_id

parser = argparse.ArgumentParser(description="Configure dataset and model parameters.")
parser.add_argument("--data", type=str, default="locomo", help="Dataset name, e.g., AR / LM / locomo")
parser.add_argument("--model", type=str, default=None, help="Override model_config.yaml chat with an ID from api_key.yaml")
parser.add_argument("--file", type=str, default="0", help="Run/experiment tag appended to result filenames")
parser.add_argument("--sample", type=int, default=None, help="Sample id to run (e.g. 42). Omit to run all samples.")
parser.add_argument("--qu", type=int, default=0, help="Dataset name, e.g., AR / LM / locomo")
parser.add_argument("--re_model", type=str, default=None, help="Optional rewrite/retrieval model ID from api_key.yaml (defaults to chat)")
parser.add_argument("--ca", type=int, default=1, help="LM category index: 0=multi-session,1=single-session-user,2=temporal-reasoning,3=single-session-preference,4=knowledge-update,5=single-session-assistant")
parser.add_argument("--lm_batch", type=int, default=1, help="LM: sessions merged per rewrite call. 1=per-session (key=session_i, compatible with existing files/per-session readers); >1=merged (key=session_first-session_last)")

# parse_known_args (not parse_args) so importing this module under a foreign argv
# (pytest, notebooks, helper scripts) does not crash on unrecognized arguments.
args, _ = parser.parse_known_args()


try:
    configured_chat, _, EMBEDDING_PATH = load_selection()
    if not (EMBEDDING_PATH / "modules.json").is_file():
        raise ValueError(f"Local Sentence Transformers model not found at {EMBEDDING_PATH} (missing modules.json)")
    MODEL = require_model_id(configured_chat if args.model is None else args.model,
                             "model_config.yaml: chat" if args.model is None else "--model")
    RE_MODEL = MODEL if args.re_model is None else require_model_id(args.re_model, "--re_model")
    API_BASE_URL, API_KEY, _ = load_provider()
except ValueError as exc:
    parser.error(str(exc))
CHOOSE_MODEL = MODEL
MODEL_NAME = MODEL
MODEL_SORT = MODEL #"anthropic/claude-sonnet-4.5"
K1=80                 # coarse retrieval breadth (embedding similarity)
K2=20                 # fine retrieval breadth (LLM re-ranking)
TAG_MAX=15            # select_key_tag: re-rank a key's tags only when it has more than this many
TAG_LIMIT=10         # select_key_tag: keep at most this many tags after re-ranking
TIME_EVENT_LIMIT=50  # answer_question_with_time: dense-time fast path threshold (locomo)
TOPIC_K=8            # select_topic: number of topic candidates
RERANK_LIMIT=20      # event_by_tag: re-rank events only when more than this many match
MAX_ROUNDS=8         # tool-calling loop: max assistant rounds
MAX_TOOL_CALLS=50    # tool-calling loop: safety cap on total tool calls
sample_id = args.sample
qu = args.qu
ca = args.ca
LM_REWRITE_BATCH = args.lm_batch  # sessions merged per LM rewrite call

dataset = args.data
DATASET = dataset
datapath = f"data/dataset_{dataset}.json"
text_tag, vector_tag = artifact_tags(MODEL, EMBEDDING_PATH, RE_MODEL)
ADDITIONAL_TK = f"_{text_tag}"
ADDITIONAL_EM = f"_{vector_tag}"
ADDITIONAL_RE = f"_{vector_tag}_{args.file}"
base_dir_t = f"data/{{dataset}}/rewrite{ADDITIONAL_TK}/"
base_dir_k = f"data/{{dataset}}/keyword{ADDITIONAL_TK}/"
base_dir_emb = f"data/{{dataset}}/embedding/{vector_tag}/"
# auto-create all output dirs so a fresh checkout runs without manual mkdir
os.makedirs(base_dir_t.format(dataset=dataset), exist_ok=True)      # data/<ds>/rewrite_<model>/
os.makedirs(base_dir_k.format(dataset=dataset), exist_ok=True)      # data/<ds>/keyword_<model>/
os.makedirs(base_dir_emb.format(dataset=dataset), exist_ok=True)    # data/<ds>/embedding/<vector_tag>/
os.makedirs(f"result/{dataset}", exist_ok=True)                    # prediction outputs
os.makedirs(f"log/{dataset}", exist_ok=True)                       # logs (also creates log/ for the run-level handler)

rewrite_template = f"data/{{dataset}}/rewrite{ADDITIONAL_TK}/{{sample_id}}_rewrite.json"
keyword_template = f"data/{{dataset}}/keyword{ADDITIONAL_TK}/{{sample_id}}_keyword.json"
embedding_template = base_dir_emb + "{sample_id}_embedding.pkl"
graph_template = f"data/{{dataset}}/graph/{vector_tag}/{{sample_id}}_graph.pkl"
result_template = f"result/{{dataset}}/{{sample_id}}_result{ADDITIONAL_RE}.jsonl"
