"""Embed posts with a frozen pretrained encoder and cache the vectors on disk."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def cache_path(
    cache_dir: str | Path,
    model_name: str,
    max_length: int,
    pooling: str = "mean",
    tag: str = "",
) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
    suffix = "" if pooling == "mean" else f"_{pooling}"
    tag_part = f"_{tag}" if tag else ""
    return Path(cache_dir) / f"{slug}_len{max_length}{suffix}{tag_part}.npz"


def _load_cache(path: Path) -> tuple[list[str], np.ndarray | None]:
    if not path.exists():
        return [], None
    data = np.load(path, allow_pickle=False)
    return list(data["ids"]), data["emb"]


def _last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return hidden[:, -1]
    seq_lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lengths]


@torch.no_grad()
def encode_posts(
    texts: dict[str, str],
    model_name: str,
    cache_dir: str | Path,
    device: torch.device,
    max_length: int = 384,
    batch_size: int = 32,
    pooling: str = "mean",
    tag: str = "",
) -> dict[str, np.ndarray]:
    """Return {reddit_id: L2-normalised embedding} (mean, CLS, or EOS pooling), encoding only uncached ids.

    When `tag` is non-empty (e.g. hashing parent-context or instruction formatting), a separate
    cache file is used so formatted post embeddings never collide with raw-text caches.
    """
    path = cache_path(cache_dir, model_name, max_length, pooling, tag=tag)
    ids, emb = _load_cache(path)
    known = set(ids)
    todo = [rid for rid in texts if rid not in known]

    if todo:
        print(f"[encode] {len(todo)} new posts with {model_name} (pooling={pooling}, tag={tag or 'raw'}) on {device}",
              flush=True)
        tok_kwargs = {"padding_side": "left"} if pooling == "eos" else {}
        tok = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        use_bf16 = device.type == "cuda" and pooling == "eos"
        model_kwargs = {"dtype": torch.bfloat16} if use_bf16 else {}
        model = AutoModel.from_pretrained(model_name, **model_kwargs).to(device).eval()
        # Sort by length so each batch pads to a similar size.
        todo.sort(key=lambda rid: len(texts[rid]))
        chunks = []
        for i in range(0, len(todo), batch_size):
            batch = [texts[rid] or " " for rid in todo[i : i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            if pooling == "cls":
                # bge / gte models are trained with the first-token embedding.
                pooled = hidden[:, 0].float()
            elif pooling == "eos":
                # Decoder-based embedding models (e.g. Qwen3-Embedding) pool at the final token.
                pooled = _last_token_pool(hidden, enc["attention_mask"]).float()
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            chunks.append(pooled.cpu().numpy())
            if (i // batch_size) % 50 == 0:
                print(f"[encode] {min(i + batch_size, len(todo))}/{len(todo)}", flush=True)
        new = np.concatenate(chunks, axis=0)
        ids = ids + todo
        emb = new if emb is None else np.concatenate([emb, new], axis=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(ids), emb=emb.astype(np.float32))
        print(f"[encode] cache saved: {path} ({emb.shape})", flush=True)

    index = {rid: i for i, rid in enumerate(ids)}
    return {rid: emb[index[rid]] for rid in texts}
