"""Step 2 of the pipeline: turn message templates into vectors.

We use a small sentence-transformer ("all-MiniLM-L6-v2", 22M parameters,
384 dimensions) - a small language model, not an LLM. It runs fine on a
laptop CPU.

Two things keep this cheap, which matters on a machine with little disk:

1. Only UNIQUE masked templates are embedded. A log file with 100,000
   lines usually has only a few thousand distinct templates, so we embed
   those and keep an index that maps every line to its template's row.
2. Vectors are stored as float16 .npy files - half the size of float32,
   with no measurable effect on cosine similarity.

The cache is keyed by the model name and the set of templates, so asking
for the same data twice never recomputes anything.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .utils import human, load_config, project_path

_MODEL_CACHE: dict = {}   # model name -> loaded SentenceTransformer


def get_model(model_name: str):
    """Load the sentence-transformer once per process."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def _cache_paths(cfg: dict, key: str) -> tuple[Path, Path]:
    """Where the vectors (.npy) and the template index (.json) live."""
    cache_dir = project_path(cfg["embed"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.npy", cache_dir / f"{key}_index.json"


def _key_for(templates: Sequence[str], model_name: str) -> str:
    """Fingerprint of (model, exact set of templates)."""
    digest = hashlib.sha1()
    digest.update(model_name.encode())
    for template in templates:            # already sorted by the caller
        digest.update(b"\x00")
        digest.update(template.encode("utf-8", "replace"))
    return f"{model_name.replace('/', '_')}_{len(templates)}_{digest.hexdigest()[:12]}"


class EmbeddingStore:
    """Unique templates + their vectors + a lookup from template to row."""

    def __init__(self, templates: List[str], vectors: np.ndarray, model_name: str):
        self.templates = templates
        self.vectors = vectors                      # (n_templates, dim) float16
        self.model_name = model_name
        self.index = {t: i for i, t in enumerate(templates)}

    # -- basic facts ------------------------------------------------
    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def nbytes(self) -> int:
        return int(self.vectors.nbytes)

    # -- lookups ----------------------------------------------------
    def row_for(self, template: str) -> int:
        """Row of one template (-1 if it was never seen)."""
        return self.index.get(template, -1)

    def rows_for(self, templates: Iterable[str]) -> np.ndarray:
        """Row index for every log line. This is the line -> vector map."""
        return np.array([self.index.get(t, -1) for t in templates], dtype=np.int32)

    def as_float32(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        """Vectors as float32, which is what PyTorch wants."""
        vecs = self.vectors if rows is None else self.vectors[rows]
        return np.asarray(vecs, dtype=np.float32)

    def normalized(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        """Unit-length vectors, so a dot product IS the cosine similarity."""
        vecs = self.as_float32(rows)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


def embed_templates(
    templates: Sequence[str],
    cfg: Optional[dict] = None,
    show_progress: bool = False,
    use_cache: bool = True,
) -> EmbeddingStore:
    """Embed a set of unique templates, using the disk cache when possible."""
    cfg = cfg or load_config()
    model_name = cfg["embed"]["model_name"]
    unique = sorted(set(templates))
    key = _key_for(unique, model_name)
    vec_path, idx_path = _cache_paths(cfg, key)

    if use_cache and vec_path.exists() and idx_path.exists():
        vectors = np.load(vec_path)
        stored = json.loads(idx_path.read_text())["templates"]
        return EmbeddingStore(stored, vectors, model_name)

    model = get_model(model_name)
    vectors = model.encode(
        unique,
        batch_size=int(cfg["embed"]["batch_size"]),
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    # float16 halves the file size; cosine similarity is unaffected in practice.
    vectors = vectors.astype(np.float16)

    if use_cache:
        np.save(vec_path, vectors)
        idx_path.write_text(json.dumps({"model": model_name, "templates": unique}))
    return EmbeddingStore(unique, vectors, model_name)


def embed_dataframe(
    df: pd.DataFrame,
    cfg: Optional[dict] = None,
    column: str = "masked",
    show_progress: bool = False,
) -> tuple[pd.DataFrame, EmbeddingStore]:
    """Embed a log DataFrame.

    Returns the frame with an `emb_row` column (which vector each line
    uses) and the EmbeddingStore holding the vectors themselves.
    """
    cfg = cfg or load_config()
    store = embed_templates(df[column].tolist(), cfg, show_progress=show_progress)
    out = df.copy()
    out["emb_row"] = store.rows_for(out[column].tolist())
    return out, store


def cache_report(cfg: Optional[dict] = None) -> dict:
    """What the embedding cache currently costs on disk."""
    cfg = cfg or load_config()
    cache_dir = project_path(cfg["embed"]["cache_dir"])
    files = sorted(cache_dir.glob("*.npy")) if cache_dir.is_dir() else []
    total = sum(f.stat().st_size for f in files)
    return {
        "files": len(files),
        "bytes": total,
        "human": human(total),
        "dir": str(cache_dir),
    }
