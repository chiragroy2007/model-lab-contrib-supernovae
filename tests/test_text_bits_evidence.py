"""Per-document evidence and the paired SE of a bits-per-byte difference."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from klab.evaluation import text_bits
from klab.probes import metrics


def _scoring(
    nats: list[float], byte_counts: list[int], *, digest: str | None = None
) -> dict[str, object]:
    """A scoring result shaped like score_documents() output."""
    total = sum(nats)
    text_bytes = sum(byte_counts)
    return {
        "protocol": text_bits.PROTOCOL,
        "documents": len(nats),
        "text_sha256": digest or text_bits.text_digest(["ab", "cd"]),
        "bytes": text_bytes,
        "targets": 4,
        "nats": total,
        "bits_per_byte": total / (math.log(2) * text_bytes),
        "document_nats": list(nats),
        "document_bytes": list(byte_counts),
    }


def test_bpb_difference_se_hand_computed_tie() -> None:
    # Documents "ab" and "cd" (2 bytes each): both sides total 6 nats over 4
    # bytes, so the aggregate bits per byte ties exactly (delta 0) while the
    # per-document differences are +1 and -1 nats. The paired SE is that
    # spread scaled to bits: 0.5 / ln 2. An aggregate-only scoring cannot
    # tell this tie from a genuinely identical per-document run.
    a = _scoring([4.0, 2.0], [2, 2])
    b = _scoring([3.0, 3.0], [2, 2])
    assert a["bits_per_byte"] == b["bits_per_byte"]
    se = text_bits.difference_se(a, b)
    assert se == pytest.approx(0.5 / math.log(2))
    assert metrics.bpb_difference_se([4.0, 2.0], [2, 2], [3.0, 3.0], [2, 2]) == se


def test_bpb_difference_se_none_without_pairing() -> None:
    # Mismatched shapes and a single paired document cannot give an SE.
    assert metrics.bpb_difference_se([4.0, 2.0], [2, 2], [3.0], [2]) is None
    assert metrics.bpb_difference_se([4.0], [2], [3.0], [2]) is None


def test_difference_se_requires_same_text_and_protocol() -> None:
    a = _scoring([4.0, 2.0], [2, 2])
    other_text = _scoring(
        [3.0, 3.0], [2, 2], digest=text_bits.text_digest(["ef", "gh"])
    )
    with pytest.raises(ValueError):
        text_bits.difference_se(a, other_text)
    older_protocol = {**a, "protocol": "klab-text-bpb-v0"}
    with pytest.raises(ValueError):
        text_bits.difference_se(a, older_protocol)


def test_difference_se_without_document_evidence_is_none() -> None:
    # Scorings that predate per-document evidence are never silently paired.
    a = _scoring([4.0, 2.0], [2, 2])
    legacy = {
        key: value
        for key, value in a.items()
        if key not in {"document_nats", "document_bytes"}
    }
    assert text_bits.difference_se(a, legacy) is None
    assert text_bits.difference_se(legacy, legacy) is None


def test_difference_se_of_a_scoring_with_itself_is_zero() -> None:
    a = _scoring([4.0, 2.0], [2, 2])
    assert text_bits.difference_se(a, a) == 0.0


def test_difference_se_rejects_mismatched_document_boundaries() -> None:
    digest = text_bits.text_digest(["a\0b", "c", "hello"])
    assert digest == text_bits.text_digest(["a", "b\0c", "hello"])
    a = _scoring([4.0, 2.0, 5.0], [3, 1, 5], digest=digest)
    b = _scoring([3.0, 3.0, 5.0], [1, 3, 5], digest=digest)
    with pytest.raises(ValueError, match="matching document byte counts"):
        text_bits.difference_se(a, b)


@pytest.mark.parametrize("field", ["protocol", "text_sha256", "document_bytes"])
def test_difference_se_rejects_missing_pairing_fields(field: str) -> None:
    a = _scoring([4.0, 2.0], [2, 2])
    del a[field]
    with pytest.raises(ValueError):
        text_bits.difference_se(a, a)


def test_score_documents_preserves_order_and_byte_counts() -> None:
    import torch

    def encode(text, *, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode("utf-8")))

    def model(x):
        return torch.zeros((*x.shape, 257))

    loaded = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=encode),
        eot_token_id=256,
        model=model,
        config=SimpleNamespace(model=SimpleNamespace(memory="none", max_seq_len=3)),
        device="cpu",
    )
    docs = ["abcde", "é", "", "a", "xyz"]
    result = text_bits.score_documents(loaded, docs, batch_size=3)
    assert result["document_bytes"] == [5, 2, 0, 1, 3]
    assert result["targets"] == 11
    assert result["document_nats"] == pytest.approx(
        [size * math.log(257) for size in [5, 2, 0, 1, 3]]
    )
    assert result["nats"] == sum(result["document_nats"])
    assert result["bits_per_byte"] == pytest.approx(math.log2(257))
    assert text_bits.difference_se(result, result) == 0.0
