"""Held-out bits per byte: a loss that does not depend on the tokenizer.

Loss per token falls when a tokenizer makes tokens longer, so it cannot compare
models with different vocabularies. Bits per byte can: the same held-out text,
the same bytes, scored by each model through its own tokenizer.

The documents come from the run's own prepared validation tokens, cut at each
``<eos>`` and decoded. Lab's ByteLevel BPE has no normalizer, so decoding
returns the source text byte for byte; a digest of the documents then proves
two runs with different tokenizers scored the same text. Each document is
scored on its own, after one ``<eos>`` token as context, every token exactly
once; its own end-of-text is not a target, so the score covers the text's bytes
and nothing else.

Scorings also keep per-document nats and byte counts, so two runs that scored
the same text (same digest) can be compared with a paired standard error over
the shared documents, not just by their aggregate bits per byte.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from klab.data.packing import supervision_requires_mask

PROTOCOL = "klab-text-bpb-v1"


def heldout_documents(run: Path, tokenizer: Any, count: int) -> list[str]:
    """The first COUNT validation documents of RUN, decoded from its prepared tokens."""
    if count < 1:
        raise ValueError("text_documents must be positive")
    root = Path(run) / "data"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    tokens = np.load(root / "validation.npy", mmap_mode="r", allow_pickle=False)
    # A Corpus mixture stores masks for both splits, even when only the
    # training schedule inserts masked positions.
    if supervision_requires_mask(manifest) and (
        manifest["source"] != "local_token_mixture"
        or not _all_validation_targets(root, tokens)
    ):
        raise ValueError(
            "bits per byte needs plain text validation; this run's validation "
            "targets are masked (chat or preference data)"
        )
    eos = tokenizer.token_to_id("<eos>")
    if eos is None:
        raise ValueError("tokenizer has no <eos> special token")
    ends = np.flatnonzero(np.asarray(tokens) == eos)
    if len(ends) < count:
        raise ValueError(
            f"bits per byte needs {count} validation documents; "
            f"the run's validation split holds {len(ends)}"
        )
    documents = []
    start = 0
    for end in ends[:count]:
        documents.append(
            tokenizer.decode(
                [int(value) for value in tokens[start:end]],
                skip_special_tokens=False,
            )
        )
        start = int(end) + 1
    return documents


def _all_validation_targets(root: Path, tokens: np.ndarray) -> bool:
    supervision = np.load(
        root / "validation_supervision.npy", mmap_mode="r", allow_pickle=False
    )
    return (
        supervision.dtype == np.dtype(bool)
        and supervision.shape == tokens.shape
        and bool(np.all(supervision))
    )


def text_digest(documents: list[str]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def score_documents(
    loaded: Any, documents: list[str], *, batch_size: int
) -> dict[str, Any]:
    """Bits per byte of DOCUMENTS under LOADED, each scored after ``<eos>``."""
    import torch
    from torch.nn import functional

    from klab.probes.scoring import encode, eot, score_tokens

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    window = loaded.config.model.max_seq_len
    start_token = eot(loaded)
    encoded = [[start_token, *encode(loaded, document)] for document in documents]
    # Byte-address memory needs each sequence's own addresses: score one by one.
    batched = loaded.config.model.memory != "byte"
    document_nats = [0.0] * len(documents)
    targets = 0
    short = [i for i, ids in enumerate(encoded) if batched and len(ids) <= window + 1]
    long = sorted(set(range(len(encoded))) - set(short))
    # Similar lengths together waste less padding; the sum does not depend on order.
    short.sort(key=lambda i: (len(encoded[i]), i))
    with torch.inference_mode():
        for first in range(0, len(short), batch_size):
            rows = [encoded[i] for i in short[first : first + batch_size]]
            width = max(len(ids) for ids in rows) - 1
            if width < 1:
                continue
            inputs = np.zeros((len(rows), width), dtype=np.int64)
            labels = np.full((len(rows), width), -100, dtype=np.int64)
            for row, ids in enumerate(rows):
                inputs[row, : len(ids) - 1] = ids[:-1]
                labels[row, : len(ids) - 1] = ids[1:]
            x = torch.from_numpy(inputs).to(loaded.device)
            y = torch.from_numpy(labels).to(loaded.device)
            logits = loaded.model(x)
            # Per-document nats first, then summed, so the reported total is
            # exactly the sum of the per-document evidence. Ignored targets
            # contribute 0, so a document with no target tokens records 0.0.
            per_document = (
                functional.cross_entropy(
                    logits.float().flatten(0, 1),
                    y.flatten(),
                    ignore_index=-100,
                    reduction="none",
                )
                .view(len(rows), width)
                .sum(dim=1)
            )
            document_values = per_document.tolist()
            for row, index in enumerate(short[first : first + batch_size]):
                document_nats[index] = document_values[row]
            targets += int((y != -100).sum())
        for index in long:
            ids = encoded[index]
            if len(ids) < 2:
                continue
            values, _ = score_tokens(loaded, ids, 1)
            document_nats[index] = -float(values.sum())
            targets += len(values)
    document_bytes = [len(document.encode("utf-8")) for document in documents]
    total = sum(document_nats)
    text_bytes = sum(document_bytes)
    if not text_bytes:
        raise ValueError("bits per byte needs documents with text")
    if not math.isfinite(total):
        raise ValueError("nonfinite held-out text loss")
    return {
        "protocol": PROTOCOL,
        "documents": len(documents),
        "text_sha256": text_digest(documents),
        "bytes": text_bytes,
        "targets": targets,
        "nats": total,
        "bits_per_byte": total / (math.log(2) * text_bytes),
        "document_nats": document_nats,
        "document_bytes": document_bytes,
    }


def difference_se(
    scored_a: Mapping[str, Any], scored_b: Mapping[str, Any]
) -> float | None:
    """Paired SE of the bits-per-byte difference between two scorings.

    Both scorings must be of the same text under the same protocol: the
    ``text_sha256`` digest exists precisely to prove that two runs (even with
    different tokenizers) scored the same documents, so it is checked here
    before anything is paired. The shared documents are the paired units, each
    contributing its nats and its bytes. None when either scoring predates
    per-document evidence.
    """
    from klab.probes.metrics import bpb_difference_se

    if scored_a.get("protocol") != PROTOCOL or scored_b.get("protocol") != PROTOCOL:
        raise ValueError("cannot compare bits per byte across protocols")
    digest = scored_a.get("text_sha256")
    if (
        not isinstance(digest, str)
        or not digest
        or digest != scored_b.get("text_sha256")
    ):
        raise ValueError(
            "paired bits per byte needs the same text: missing or different text_sha256"
        )
    for score in (scored_a, scored_b):
        if "document_nats" not in score and "document_bytes" not in score:
            return None
        if "document_nats" not in score or "document_bytes" not in score:
            raise ValueError("incomplete bits per byte document evidence")
    if scored_a["document_bytes"] != scored_b["document_bytes"]:
        raise ValueError("paired bits per byte needs matching document byte counts")
    return bpb_difference_se(
        scored_a["document_nats"],
        scored_a["document_bytes"],
        scored_b["document_nats"],
        scored_b["document_bytes"],
    )
