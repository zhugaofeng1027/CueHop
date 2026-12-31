"""Bounded, no-thinking streaming for new v5A graph preprocessing only."""

import json
import re
from collections import Counter
from time import monotonic

from benchmarks.mini import Runner, write_json
from common.model_settings import supports_thinking_params

STREAM_SPEC = dict(reasoning_effort="none", max_tokens=32768, read_timeout=35, wall_timeout=480,
                   stream=True, retries=0, rewrite_checkpoint=True, segmentation="none",
                   response_format="json_object", parser="strict_with_whole_response_wrapper")


class BuildCallError(RuntimeError):
    pass


def decode_object(stage, text):
    # Only remove a known wrapper around the entire response. Do not salvage
    # nested objects, mend invalid syntax, or discard trailing partial output.
    text = text.strip().removeprefix("\ufeff").lstrip()
    text = re.sub(r"^(?:assistantfinal|final)\s*(?=[{`])", "", text, flags=re.I)
    if fenced := re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", text, flags=re.I | re.S):
        text = fenced[1].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        # Error location and diagnostic only; the generated dialogue stays private.
        raise BuildCallError(f"{stage}: invalid JSON object ({exc.msg}, line {exc.lineno}, "
                             f"column {exc.colno}, offset {exc.pos} of {len(text)})") from None
    if not isinstance(obj, dict):
        raise BuildCallError(f"{stage}: invalid JSON object (top level is not an object)")
    return obj


def stream_object(client, model, stage, system, user):
    started = monotonic()
    content, finish, usage, visible = [], None, None, 0
    kwargs = dict(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0, top_p=1.0, seed=66,
        max_tokens=STREAM_SPEC["max_tokens"], stream=True, stream_options={"include_usage": True},
        response_format={"type": STREAM_SPEC["response_format"]},
    )
    if supports_thinking_params(model):
        kwargs["reasoning_effort"] = STREAM_SPEC["reasoning_effort"]
    with client.chat.completions.create(**kwargs) as stream:
        for chunk in stream:
            if monotonic() - started > STREAM_SPEC["wall_timeout"]:
                raise BuildCallError(f"{stage}: wall timeout, received {visible} characters")
            if chunk.usage is not None:
                usage = chunk.usage.completion_tokens
            for choice in chunk.choices:
                delta = choice.delta
                if getattr(delta, "reasoning_content", None):
                    raise BuildCallError(f"{stage}: gateway unexpectedly returned reasoning")
                if delta.content:
                    if not content:
                        print(f"{stage}: first visible text after {monotonic() - started:.1f}s", flush=True)
                    content.append(delta.content)
                    visible += len(delta.content)
                if choice.finish_reason:
                    finish = choice.finish_reason
    print(f"{stage}: finish={finish} visible_chars={visible} completion_tokens={usage} "
          f"elapsed={monotonic() - started:.1f}s", flush=True)
    if finish != "stop" or not content:
        raise BuildCallError(f"{stage}: incomplete output ({finish}, {visible} characters)")
    return decode_object(stage, "".join(content))


class StreamGraphRunner(Runner):
    def _build_session(self, text, path, dataset):
        import httpx
        from openai import OpenAI

        from agent.agent import Agent
        from prompts.prompts import Prompts
        from prompts.schema import check_key_json, check_rewrite_json

        prefix = path.stem[:12]
        checkpoint = self.cache / "rewrites" / path.name
        if checkpoint.resolve() != checkpoint:
            raise BuildCallError("Refusing a redirected rewrite checkpoint")
        with OpenAI(api_key=self.config.API_KEY, base_url=self.config.API_BASE_URL,
                    timeout=httpx.Timeout(STREAM_SPEC["read_timeout"], connect=6),
                    max_retries=STREAM_SPEC["retries"]) as client:
            if checkpoint.is_file():
                rewrite = json.loads(checkpoint.read_text())
                print(f"{prefix}: reusing validated rewrite", flush=True)
            else:
                rewrite = stream_object(client, self.config.MODEL, f"{prefix} rewrite", Prompts.REWRITE_SYSTEM_PROMPT,
                                        Prompts.extract_rewrite_prompt(json.dumps(text, ensure_ascii=False)))
                Agent._normalize_sentence_ids(rewrite)
            okay, _ = check_rewrite_json(rewrite, text)
            if not okay or not rewrite.get("sentence"):
                raise BuildCallError(f"{prefix} rewrite: schema validation failed")
            if not checkpoint.exists():
                write_json(checkpoint, rewrite)

            rows = [{k: row[k] for k in ("id", "text")} for row in rewrite["sentence"]]
            keys = stream_object(client, self.config.MODEL, f"{prefix} keywords", Prompts.KEYWORD_SYSTEM_PROMPT,
                                 Prompts.extract_keyword_prompt(json.dumps(rows, ensure_ascii=False), "[]"))
            okay, _ = check_key_json(keys, rows)
            if not okay or Counter(row["sentence_id"] for row in keys["sentence"]) != Counter(row["id"] for row in rows):
                raise BuildCallError(f"{prefix} keywords: invalid schema or incomplete sentence IDs")
        write_json(path, [rewrite, keys])
        return rewrite, keys
