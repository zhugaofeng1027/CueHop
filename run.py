"""
Main entry: tool-calling QA over a graph-structured episodic memory of conversations.

Pipeline (per sample):
  rewrite (per-session rewrite/sentence extraction) -> embed (sentence/topic vectors) -> extract_keyword (keywords)
  -> store (build the graph memory) -> per question answer_question (coarse K1 -> fine K2 -> tool-calling loop)

Usage:
  python run.py --data locomo --file <tag> [--sample 42]
  python run.py --data LM --file <tag> --ca {0|1|2}   # uses model_config.yaml
"""

from agent.tools import TOOLS
import os
import json
import re
from llm.controller import LLM
from memory.controller import MemoryController
from memory.system import MemorySystem
from agent.agent import Agent
from common import config
from pathlib import Path
from data.get_data import get_data
import numpy as np
import logging
from common.logging_utils import per_sample_log
from data.embed_rewrite import embed_sample

logger = logging.getLogger(__name__)

def get_question(dataset, agent, question_list, sample_id, memory, result_path, question_embeddings=None):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    logger.info(f"---------------{sample_id}-------------------")

    qa_list = question_list[sample_id]
    memory_system = agent.memory  # shared read-only after store_raw_text / store_keyword

    # resumable: use the line count of result_path as the cursor, skip already-done questions
    done_count = 0
    if os.path.exists(result_path):
        with open(result_path, encoding="utf-8") as _f:
            done_count = sum(1 for line in _f if line.strip())
    if done_count >= len(qa_list):
        logger.info(f"All {len(qa_list)} questions already done for {sample_id}, skipping.")
        return
    if done_count > 0:
        logger.info(f"Resuming {sample_id} from question {done_count + 1} (already done: {done_count})")

    remaining = list(enumerate(qa_list, start=1))[done_count:]

    def _run_one_question(i, qa):
        category = qa.get("category")
        question = Agent.question_format(dataset, qa)
        evidence_labels = qa.get("evidence")

        # each thread gets its own LLM + MemoryController + Agent
        q_llm = LLM()
        q_mc = MemoryController(memory_system, q_llm)
        q_agent = Agent(q_llm, memory_system, q_mc)

        # For LM temporal questions, inject question_date as the current_date anchor
        # (leave question_time empty so retrieval keeps the main path + navigation).
        override_question_time = None
        lm_current_date = None
        if dataset == "LM" and category == "temporal-reasoning":
            qdr = qa.get("question_date")  # "2023/04/01 (Sat) 08:09"
            if qdr:
                lm_current_date = qdr.split(" ")[0].replace("/", "-")  # "2023-04-01"
        try:
            question_emb = question_embeddings[i - 1]
            results, evidence_support = q_agent.answer_question(
                question, category, question_emb, override_question_time, lm_current_date)
        except Exception as e:
            logger.error(f"question{i} failed: {e}", exc_info=True)
            return i, {
                "answer": qa.get("answer"), "prediction": "ERROR", "category": category,
                "evidence": evidence_labels, "question": qa.get("question"),
                "prediction_context": [], "sample": sample_id,
            }

        evaluation = {
            "answer": qa.get("answer"), "prediction": results, "category": category,
            "evidence": evidence_labels, "question": qa.get("question"),
            "prediction_context": evidence_support, "sample": sample_id,
        }
        return i, evaluation

    # multithreaded execution: store results in a dict by index i, then read in order when writing
    MAX_WORKERS = 10
    results_dict: dict = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_i = {executor.submit(_run_one_question, i, qa): i for i, qa in remaining}
        for fut in as_completed(future_to_i):
            i = future_to_i[fut]
            try:
                results_dict[i] = fut.result()
            except Exception as e:
                logger.error(f"question{i} future raised: {e}", exc_info=True)
                results_dict[i] = None  # mark failure; skip when writing

    # write results in submission order to keep file line order consistent with question numbers
    for i, qa in remaining:
        result_tuple = results_dict.get(i)
        if result_tuple is None:
            logger.error(f"question{i} has no result, skipping write.")
            continue

        i, evaluation = result_tuple
        logger.info(f"---------------question{i}-------------------")
        with open(result_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(evaluation, ensure_ascii=False, default=list) + "\n")







import pickle
def get_conv_embeddings(embedding_path):
    database = pickle.load(open(embedding_path, 'rb'))
    embeddings = database.get("embeddings")
    sentence_id = database.get("sentence_id")
    topic_embeddings = database.get("topic")
    topic_id = database.get("topic_list")
    question_embeddings = database.get("question_embeddings")
    id2emb = {i: embeddings[r] for r, i in enumerate(sentence_id)}
    tid2emb = {i: topic_embeddings[r] for r, i in enumerate(topic_id)}
    return id2emb, question_embeddings, topic_id, topic_embeddings



        # print(top_embs[0])


def main():

    dataset = config.dataset
    datapath = config.datapath
    conversation_list, question_list, raw_conversation_list, raw_text_list = get_data(dataset, datapath)
    i=0
    # category labels per dataset. LM: filter samples by category via --ca (each sample is one category).
    # locomo: reference labels only — a conversation mixes all categories, so run.py runs every question (no --ca filter).
    category_dict = {
        "LM": {
            0: "multi-session",
            1: "single-session-user",
            2: "temporal-reasoning",
            3: "single-session-preference",
            4: "knowledge-update",
            5: "single-session-assistant",
        },
        "locomo": {
            1: "multi-hop",
            2: "temporal",
            3: "open-domain",
            4: "single-hop",
            5: "adversarial",
        },
    }

    for sample_id, sample in conversation_list.items():
        llm = LLM()
        memory_system = MemorySystem()
        memory_controller = MemoryController(memory_system, llm)
        agent = Agent(llm, memory_system, memory_controller)
        # i+=1

        # [LM] for LM, select samples by category (sample_id is hex, cannot use the split('-') scheme)
        if dataset == "LM":
            cat = question_list[sample_id][0].get("category")
            if cat != category_dict["LM"][config.ca]:
                continue
        else:
            if config.sample_id is not None:
                num = int(sample_id.split('-')[1])
                if num != config.sample_id:
                    continue
        with per_sample_log(sample_id=sample_id, dataset=dataset):
            logging.info(f"=== Start processing sample {sample_id} ===")
            rewrite_path = config.rewrite_template.format(dataset=dataset, sample_id=sample_id)
            if not os.path.exists(rewrite_path):
                agent.rewrite_sample(sample, rewrite_path)
            else:
                logging.info(f"Rewrite for sample {sample_id} already exists, skipping.")

            keyword_path = config.keyword_template.format(dataset=dataset, sample_id=sample_id)
            if not os.path.exists(keyword_path):
                agent.extract_keyword_sample(keyword_path, rewrite_path)
            else:
                logging.info(f"Keyword for sample {sample_id} already exists, skipping.")

            embedding_path = config.embedding_template.format(dataset=dataset, sample_id=sample_id)
            if not os.path.exists(embedding_path):
                embed_sample(question_list[sample_id], rewrite_path, embedding_path)
            else:
                logging.info(f"Embedding for sample {sample_id} already exists, skipping.")

            raw_text = raw_text_list[sample_id]

            conv_embeddings, question_embeddings, topic_id_list, topic_embeddings = get_conv_embeddings(embedding_path)
            agent.store_raw_text(raw_text, conv_embeddings, topic_id_list, topic_embeddings)

            agent.store_keyword(keyword_path, rewrite_path)

            graph_path = config.graph_template.format(dataset=dataset, sample_id=sample_id)
            memory_system.save(graph_path)
            logger.info("Saved graph to %s (%d episode nodes, %d links)", graph_path,
                        len(memory_system.episode_events), len(memory_system.episode_links))

            result_path = config.result_template.format(dataset=dataset, sample_id=sample_id)
            get_question(dataset, agent, question_list, sample_id, memory_system, result_path, question_embeddings)

def log_config(config_module):
    logging.info("========== CONFIGURATION ==========")
    for name in dir(config_module):
        if not re.match(r'^[A-Z0-9_]+$', name):
            continue
        if any(kw in name.lower() for kw in ["key", "url", "secret", "password"]):
            # logging.info(f"{name} = [HIDDEN]")
            continue
        value = getattr(config_module, name)
        logging.info(f"{name} = {value}")
    logging.info("===================================")


# logging_utils.py
import os
import logging
from contextlib import contextmanager



if __name__ == "__main__":
    # init logging
    global_file_handler = logging.FileHandler(
        f"log/run_{config.DATASET}{config.ADDITIONAL_TK}{config.ADDITIONAL_RE}.log",
        encoding="utf-8"
    )
    stream_handler = logging.StreamHandler()

    logging.basicConfig(
        level=logging.INFO,  # log INFO and above
        format='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[global_file_handler, stream_handler]
    )

    logging.info("=== Program start ===")
    log_config(config)
    # IMPORTANT: right after configuring, detach the 'aggregate log file' handler
    root_logger = logging.getLogger()
    root_logger.removeHandler(global_file_handler)
    global_file_handler.close()
    main()
