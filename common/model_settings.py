"""Shared model selection for inference and evaluation (no CLI side effects)."""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _read_mapping(name):
    try:
        with (ROOT / name).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except FileNotFoundError:
        raise ValueError(f"Missing {name} in the repository root") from None
    except yaml.YAMLError as exc:
        # A parser traceback can include the source line containing an API key.
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark is not None else ""
        raise ValueError(f"Invalid YAML in {name}{location}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{name} must contain a YAML mapping")
    return data


def _required_string(data, field, source):
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: {field} must be a non-empty string")
    return value.strip()


@lru_cache(maxsize=1)
def load_selection():
    data = _read_mapping("model_config.yaml")
    chat = _required_string(data, "chat", "model_config.yaml")
    judge = _required_string(data, "judge", "model_config.yaml")
    path = Path(_required_string(data, "embedding", "model_config.yaml"))
    # Normalize relative paths for stable cache names. Preserve a subdirectory's
    # name if it is a symlink to model weights on a different volume.
    parts = path.parts
    if not parts or parts[0] != "embedding" or ".." in parts:
        raise ValueError("model_config.yaml: embedding must be 'embedding' or 'embedding/<model>'")
    return chat, judge, ROOT / path


@lru_cache(maxsize=1)
def load_provider():
    data = _read_mapping("api_key.yaml").get("qianfan")
    if not isinstance(data, dict):
        raise ValueError("api_key.yaml must contain a qianfan mapping")
    source = "api_key.yaml: qianfan"
    base_url = _required_string(data, "base_url", source)
    api_key = _required_string(data, "apiKey", source)
    entries = data.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{source}.models must be a non-empty list of model IDs")
    model_ids = tuple(
        _required_string(entry if isinstance(entry, dict) else {"id": entry}, "id",
                         f"{source}.models[{index}]")
        for index, entry in enumerate(entries)
    )
    return base_url, api_key, model_ids


def require_model_id(model_id, field):
    _, _, model_ids = load_provider()
    if model_id not in model_ids:
        raise ValueError(f"{field}: {model_id!r} is not in api_key.yaml qianfan.models. "
                         f"Available IDs: {', '.join(model_ids)}")
    return model_id


def artifact_component(value):
    """Use model IDs in filenames without treating '/' etc. as path syntax."""
    if "__" not in value and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        return value
    slug = re.sub(r"[^A-Za-z0-9._-]+|_{2,}", "-", value).strip(".-_")[:48] or "model"
    return f"{slug}-{hashlib.sha256(value.encode()).hexdigest()[:12]}"


def artifact_tags(chat_model, embedding_path, rewrite_model=None):
    text_tag = artifact_component(chat_model)
    if rewrite_model and rewrite_model != chat_model:
        text_tag += f"__rewrite-{artifact_component(rewrite_model)}"
    embed_tag = artifact_component(embedding_path.relative_to(ROOT).as_posix())
    return text_tag, f"{text_tag}__emb-{embed_tag}"
