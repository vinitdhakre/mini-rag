import pytest

from app.mmr import mmr

Q = [1.0, 0.0]
DOCS = [
    [1.0, 0.0],  # 0: perfect match
    [0.99, 0.01],  # 1: near-duplicate of 0
    [0.6, 0.8],  # 2: less relevant but different
]


def test_lambda_one_is_plain_topk():
    assert mmr(Q, DOCS, 3, lambda_mult=1.0) == [0, 1, 2]


def test_diversity_prefers_distinct_second_pick():
    # lambda=0.3 weighs redundancy heavily: doc 1 (near-duplicate of 0) scores -0.40, doc 2 scores -0.24
    assert mmr(Q, DOCS, 2, lambda_mult=0.3)[:2] == [0, 2]
    assert mmr(Q, DOCS, 2, lambda_mult=0.9)[:2] == [0, 1]  # mostly relevance: the duplicate wins


def test_k_larger_than_docs_and_empty():
    assert sorted(mmr(Q, DOCS, 10)) == [0, 1, 2]
    assert mmr(Q, [], 3) == []
    assert mmr(Q, DOCS, 0) == []


def test_invalid_lambda():
    with pytest.raises(ValueError):
        mmr(Q, DOCS, 2, lambda_mult=1.5)
