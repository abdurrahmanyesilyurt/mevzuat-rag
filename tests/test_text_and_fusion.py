from mevzuat_rag.embeddings import HashingEmbedder
from mevzuat_rag.evaluation import score_ranking
from mevzuat_rag.search import reciprocal_rank_fusion
from mevzuat_rag.text import tr_lower, words


def test_turkish_lowercase():
    assert tr_lower("İŞVEREN IŞIK İzin") == "işveren ışık izin"
    assert words("İşveren, (1) fıkrayı İHLAL eder.") == ["işveren", "1", "fıkrayı", "ihlal", "eder"]


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion({"vector": ["a", "b", "c"], "keyword": ["b", "d"]}, k=60)
    # b is in both lists; d (rank 2) beats c (rank 3) although they come from different lists
    assert [doc for doc, _ in fused] == ["b", "a", "d", "c"]
    assert fused[0][1] == 1 / 61 + 1 / 62


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(64)
    a, b = e.embed_query("işveren risk"), e.embed_query("işveren risk")
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    close = sum(x * y for x, y in zip(a, e.embed_query("işverenin riski"), strict=True))
    far = sum(x * y for x, y in zip(a, e.embed_query("çevre kirliliği"), strict=True))
    assert close > far


def test_score_ranking():
    m = score_ranking(["6331:6", "6331:10", "16925:6"], ["6331:10", "16925:6"])
    assert m["hit@1"] == 0.0
    assert m["hit@3"] == 1.0
    assert m["recall@3"] == 1.0
    assert m["recall@1"] == 0.0
    assert m["mrr"] == 0.5
