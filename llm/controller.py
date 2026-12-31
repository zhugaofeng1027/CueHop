import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import json
import time
from httpx import Timeout
from copy import deepcopy
from typing import List, Dict, Any, Optional, Callable, Tuple, Union
from openai import OpenAI, APIStatusError, APIConnectionError, APIResponseValidationError
from prompts.prompts import Prompts
from common.utils import extract_json_from_content, extract_final_answer_fallback
from common.model_settings import (
    is_unsupported_thinking_param_error,
    strip_thinking_params,
    supports_thinking_params,
)
from common import config
import logging
logger = logging.getLogger(__name__)

_UNSUPPORTED_THINKING_TARGETS: set[tuple[str, str]] = set()

class LLM:
    def __init__(self, trace=None):
        # Long batch runs already retry incomplete cases after each pass.
        self._defer_retries = os.getenv("CUEHOP_DEFER_REQUEST_RETRIES") == "1"
        read_timeout = float(os.getenv("CUEHOP_READ_TIMEOUT", "120"))
        self.client = OpenAI(api_key=config.API_KEY,
                             base_url=config.API_BASE_URL,
                             timeout=Timeout(read_timeout, connect=8.0) if self._defer_retries else 120.0,
                             max_retries=0 if self._defer_retries else 3)
        self.model = config.MODEL
        self.trace = trace

    def chat_with_tool(
            self,
            *,
            messages: List[Dict[str, Any]],
            model: str = config.MODEL,
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Any] = "auto",
            use_tool: bool = True,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: Optional[int] = 66,
            max_retries: int = 3,
            backoff: float = 1.5,
            **extra  # extra params, e.g. response_format
    ):
        """
        Robust wrapper around client.chat.completions.create:
        - catches 429/5xx/connection/validation errors with exponential backoff
        - supports passing tools / tool_choice
        - returns the OpenAI SDK ChatCompletion object
        """
        req = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        if use_tool:
            req["tools"] = tools
            req["tool_choice"] = tool_choice
        if extra:
            req.update(extra)

        target_key = (str(config.API_BASE_URL), str(model))
        if target_key in _UNSUPPORTED_THINKING_TARGETS or not supports_thinking_params(model):
            strip_thinking_params(req)

        event = self.trace.start(req) if self.trace is not None else None

        last_exc: Optional[Exception] = None
        if self._defer_retries:
            max_retries = min(max_retries, 1)
        attempt = 0
        stripped_retry = False
        while attempt < max_retries:
            attempt += 1
            try:
                if event is not None:
                    event["wrapper_attempts"] += 1
                resp =  self.client.chat.completions.create(**req)
                if event is not None:
                    self.trace.finish(event, resp)
                return resp
            except APIStatusError as e:
                status = getattr(e, "status_code", None)
                if event is not None:
                    event["errors"].append(status)
                text = getattr(getattr(e, "response", None), "text", "") or str(e)
                logger.warning(f"APIStatusError {status}: {text[:400]}")
                if status == 400 and not stripped_retry and is_unsupported_thinking_param_error(text):
                    if strip_thinking_params(req):
                        _UNSUPPORTED_THINKING_TARGETS.add(target_key)
                        stripped_retry = True
                        attempt -= 1
                        logger.warning(f"Model {model!r} rejected thinking/reasoning params; retrying without them.")
                        continue
                if status in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(backoff ** attempt)
                    continue
                elif status == 400:
                    return "400"
                last_exc = e
                break


            except (APIConnectionError, APIResponseValidationError) as e:
                if event is not None:
                    event["errors"].append(type(e).__name__)
                logger.warning(f"Connection/Validation error: {repr(e)}")
                if attempt < max_retries:
                    time.sleep(backoff ** attempt)
                    continue
                last_exc = e
                break

            except Exception as e:
                if event is not None:
                    event["errors"].append(type(e).__name__)
                logger.warning(f"Unexpected error: {repr(e)}", exc_info=True)
                if attempt < max_retries:
                    time.sleep(backoff ** attempt)
                    continue
                last_exc = e
                break

        if last_exc:
            raise last_exc

    def chat_with_tools_once(
            self,
            *,
            system_prompt: Optional[str] = None,
            user_obj: Optional[Dict[str, Any]] = None,
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Any] = "auto",
            model: str = config.MODEL,
            temperature: float = 0.0,
            # an executor: takes one or a list of tool_calls, returns one or many tool messages (dict or list[dict])
            category: Union[str, int, None] = None,
            execute_tool: Optional[Callable] = None,
            max_rounds: int = config.MAX_ROUNDS,  # max rounds (assistant->tool->assistant is one round)
            max_tool_calls: int = config.MAX_TOOL_CALLS,  # max tool calls per session (safety cap)
            before_answer: Optional[Callable] = None,
            first_messages: Optional[List[Dict[str, Any]]] = None,
            after_tools: Optional[Callable] = None,
            stop_after_tools: Optional[Callable] = None,
            **extra
    ) -> Tuple[str, list]:
        """
        Returns (answer, supports). ``first_messages`` replays the original request.
        With no callback, legacy end-of-loop prompts still apply after round one.
        ``after_tools(round_id, messages, calls, results)`` returns
        (next_messages, stop_exploration) after a completed tool batch. Enabling
        it keeps the original system prompt and reserves the last round for answering.
        ``stop_after_tools`` only requests the legacy final round, without editing
        the accumulated messages or changing the normal round schedule.
        """

        def _append_if_list(target_list: List[Dict[str, Any]], maybe_list_or_item):
            if maybe_list_or_item is None:
                return
            if isinstance(maybe_list_or_item, list):
                target_list.extend(maybe_list_or_item)
            else:
                target_list.append(maybe_list_or_item)

        # -------- init conversation --------
        messages: List[Dict[str, Any]] = []
        if first_messages is not None:
            messages = deepcopy(list(first_messages))
        elif system_prompt:
            if category == 3:
                messages.append({"role": "system", "content": Prompts.ANSWER_SYSTEM_TOOL_PROMPT3})
            else:
                # [fix] previously hard-coded ANSWER_SYSTEM_TOOL_PROMPT, ignoring the passed system_prompt,
                # so LM's ANSWER_SYSTEM_TOOL_PROMPT_LM (temporal/how-many rules) never took effect. Use the passed value.
                messages.append({"role": "system", "content": system_prompt})
        if first_messages is None:
            messages.append({"role": "user", "content": json.dumps(user_obj, ensure_ascii=False)})


        tool_calls_used = 0
        revisited = False
        answer_only = False
        stop_requested = False
        ans_obj = {"answer": "no information available", "supports": []}

        # -------- multi-round loop: assistant -> (tools) -> assistant --------
        for round_id in range(1, max_rounds + 1):
            # 1) get the model reply (collect the full message before executing any tool_call)

            replay_first = first_messages is not None and round_id == 1
            if after_tools is None and not replay_first and (stop_requested or round_id == max_rounds):
                messages[0]["content"] = Prompts.ANSWER_SYSTEM_PROMPT_FINAL
                messages.append({'role': 'user',
                                 'content': 'This is the final round. You must select the answer mode and output ONLY valid JSON: '
                                            '{"mode": "answer", "answer": "...", "supports": [...]}.'})
            if after_tools is None and not replay_first and not stop_requested and (round_id == max_rounds-1) and (category == 2):
                messages.append({'role': 'user',
                                 'content': 'This is the final tool round. You must call query_conversation_time for relevant event. '})
            logger.info(f"---------- input (round {round_id}) ---------")
            trace_round = self.trace.round(round_id, messages) if self.trace is not None else None
            forced = stop_requested or (after_tools is not None and (answer_only or round_id == max_rounds or max_tool_calls == 0))
            final_round = bool(forced or round_id == max_rounds)
            request = dict(
                messages=list(messages),
                model=model,
                tools=tools,
                tool_choice="none" if forced and tools else tool_choice,
                stream=False,  # important: receive the full message first
                # keep if the SDK supports parallel tool calls; ignore otherwise
                parallel_tool_calls=True,
                temperature=temperature,
                **extra
            )
            if final_round:
                # Closing round: omit tool definitions so the model cannot emit
                # tool_calls or DSML tool markup text on its final attempt.
                request["use_tool"] = False
            comp = self.chat_with_tool(**request)
            if comp == "400":
                return "no information available", []
            if comp is None or not getattr(comp, "choices", None):
                logger.warning(f"LLM returned empty/None choices at round {round_id}, treating as no answer.")
                return "no information available", []
            msg = comp.choices[0].message.model_dump()
            messages.append(msg)

            logger.info(f"---------- output (round {round_id}) ---------")
            logger.info(msg)

            # 2) if the assistant text already gives a JSON answer, try to parse it
            raw_content = msg.get("content") or ""
            ans_obj = None
            try:
                parsed_ans = extract_json_from_content(raw_content)
            except Exception as e:
                logger.debug(f"extract_json failed (round {round_id}): {e}; head={raw_content[:200]!r}")
                parsed_ans = None

            tool_calls = msg.get("tool_calls") or []
            has_valid_answer = (isinstance(parsed_ans, dict)
                                and isinstance(parsed_ans.get("answer"), str)
                                and bool(parsed_ans["answer"].strip()))
            standard_answer = isinstance(parsed_ans, dict) and parsed_ans.get("mode") == "answer"
            if standard_answer and has_valid_answer:
                ans_obj = parsed_ans
            elif has_valid_answer and (final_round or not tool_calls):
                ans_obj = {
                    "mode": "answer",
                    "answer": parsed_ans["answer"].strip(),
                    "supports": parsed_ans.get("supports") if isinstance(parsed_ans.get("supports"), list) else [],
                }

            if ans_obj is not None:
                if final_round and (not isinstance(ans_obj.get("answer"), str) or not ans_obj["answer"].strip()):
                    return "no information available", []
                if before_answer is not None and not revisited:
                    revisited = True
                    # The candidate must not be part of the new evidence or visible to the final request.
                    revised = before_answer(messages[:-1], ans_obj)
                    if revised is not None:
                        if self.trace is not None:
                            self.trace.round(round_id, revised)["answer_revision"] = True
                        final = self.chat_with_tool(messages=revised, model=model, tools=tools, tool_choice="none",
                            stream=False, parallel_tool_calls=True, temperature=temperature, **extra)
                        if final != "400" and getattr(final, "choices", None):
                            try:
                                candidate = extract_json_from_content(final.choices[0].message.content or "")
                            except (ValueError, TypeError):
                                candidate = None
                            if isinstance(candidate, dict) and candidate.get("mode") == "answer" and isinstance(
                                    candidate.get("answer"), str) and candidate["answer"].strip():
                                ans_obj = candidate
                # final answer obtained
                logger.info(f"[round {round_id}] final answer: {ans_obj}")
                break

            if final_round:
                fallback = extract_final_answer_fallback(raw_content)
                ans_obj = {"answer": fallback.get("answer", "no information available"),
                           "supports": fallback.get("supports") if isinstance(fallback.get("supports"), list) else []}
                logger.info(f"[round {round_id}] final answer (fallback): {ans_obj}")
                break

            # 3) if tools are needed and an executor is provided: run all tool_calls
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and execute_tool:
                # accounting and safety cap
                if tool_calls_used + len(tool_calls) > max_tool_calls:
                    # exceeded the safety cap; truncate
                    tool_calls = tool_calls[: max(0, max_tool_calls - tool_calls_used)]
                if after_tools is not None:
                    if not tool_calls:
                        messages.pop()  # Do not send an unmatched assistant tool request.
                        answer_only = True
                        continue
                    messages[-1] = {**msg, "tool_calls": tool_calls}
                tool_calls_used += len(tool_calls)

                tool_results_messages: List[Dict[str, Any]] = []

                # execute all tool_calls in one batch; normalize to list[dict]
                batch_result = execute_tool(tool_calls)
                if isinstance(batch_result, list):
                    tool_results = batch_result
                elif isinstance(batch_result, dict):
                    tool_results = [batch_result]
                else:
                    tool_results = []

                # write results (must be role="tool" messages) back into messages
                # if the executor returned only content, wrap it as a standard tool message
                # allow the executor to return full tool messages; otherwise fill them in
                for idx, tc in enumerate(tool_calls):
                    # match the current tool_call's result; tolerate non-1:1 returns from execute_tool
                    r = tool_results[idx] if idx < len(tool_results) else None
                    if isinstance(r, dict) and r.get("role") == "tool" and r.get("tool_call_id"):
                        # already a full tool message
                        tool_results_messages.append(r)
                    else:
                        # wrap
                        content = r if isinstance(r, str) else json.dumps(r or {}, ensure_ascii=False)
                        tool_results_messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": (tc.get("function") or {}).get("name", "memory_dispatcher"),
                            "content": content
                        })

                # feed back all tool results, then continue to the next round
                if trace_round is not None:
                    self.trace.tool_results(trace_round, tool_calls, tool_results_messages)
                _append_if_list(messages, tool_results_messages)
                if after_tools is not None:
                    messages, answer_only = after_tools(round_id, messages, tool_calls, tool_results_messages)
                    answer_only = answer_only or tool_calls_used >= max_tool_calls
                if stop_after_tools is not None and tool_calls and round_id < max_rounds:
                    stop_requested = stop_after_tools(round_id, tool_results_messages)

                # next round: let the model decide after seeing the tool results
                tool_choice = "auto"  # keep auto for later rounds
                continue

            # 4) no tool_calls: either it answered (broke above), or it won't call tools anymore
            #    so end the loop and return the current messages.
            logger.info(f"[round {round_id}] no tool_calls; finish.")
            continue

        return ans_obj.get("answer"), ans_obj.get("supports")

    def chat_text(
            self,
            *,
            messages: List[Dict[str, Any]],
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Any] = "auto",
            model: str = config.MODEL,
            temperature: float = 0.0,
            **extra
    ) -> str:

        max_attempts = 3
        json_out = None

        for attempt in range(max_attempts):

            comp = self.chat_with_tool(
                messages=messages, model=model, tools=tools, tool_choice=tool_choice, use_tool=False,
                temperature=temperature, **extra
            )
            ch0 = comp.choices[0]
            msg = getattr(ch0, "message", None)

            if msg is not None:
                c = msg.content
                if isinstance(c, list):  # rich content structure
                    text = "".join(
                        getattr(p, "text", "") for p in c
                        if getattr(p, "type", "") == "text"
                    )
                else:
                    text = c or ""
            else:
                text = getattr(ch0, "text", "") or ""

            try:
                json_out = json.loads(text)
                break
            except json.JSONDecodeError:
                try:
                    json_out = extract_json_from_content(text)
                    break
                except (json.JSONDecodeError, ValueError) as e:
                    # log the error and keep retrying even if parsing fails
                    logger.warning(f"chat_text: failed to parse JSON on attempt {attempt}: {e}")
                    continue
        return json_out
