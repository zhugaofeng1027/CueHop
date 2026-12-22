import os
from functools import lru_cache

# avoid torchvision compatibility issues when importing torch
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["DISABLE_TORCHVISION"] = "1"

from common.model_settings import load_selection


@lru_cache(maxsize=1)
def _load_embedding_model():
    from sentence_transformers import SentenceTransformer

    _, _, model_path = load_selection()
    if not (model_path / "modules.json").is_file():
        raise ValueError(f"Local Sentence Transformers model not found at {model_path} (missing modules.json)")
    return SentenceTransformer(str(model_path), local_files_only=True, trust_remote_code=False)


def get_embeddings(inputs, mode='context'):
    """Use the same local encoder for both document and query vectors."""
    model = _load_embedding_model()
    return model.encode(inputs, batch_size=24, normalize_embeddings=True, convert_to_numpy=True)
