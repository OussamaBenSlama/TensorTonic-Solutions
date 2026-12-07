import numpy as np 

def hybrid_rrf_search(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    bm25_scores: np.ndarray,
    doc_ids: list[str],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse dense cosine similarity and sparse BM25 using RRF."""

    rank_embed = []
    query_norm = np.linalg.norm(query_embedding)

    for i, doc in enumerate(doc_embeddings):
        doc_norm = np.linalg.norm(doc)

        if doc_norm == 0 or query_norm == 0:
            dist = 0.0
        else:
            dist = np.dot(doc, query_embedding) / (doc_norm * query_norm)

        rank_embed.append((dist, i))

    rank_bm25 = [
        (bm25_scores[i], i)
        for i in range(len(bm25_scores))
    ]

    rank_bm25.sort(key=lambda x: (-x[0], doc_ids[x[1]]))
    rank_embed.sort(key=lambda x: (-x[0], doc_ids[x[1]]))

    ranks = [[] for _ in range(len(rank_bm25))]

    for rank_idx, (_, doc_idx) in enumerate(rank_bm25):
        ranks[doc_idx].append(rank_idx)

    for rank_idx, (_, doc_idx) in enumerate(rank_embed):
        ranks[doc_idx].append(rank_idx)

    rrf = []

    for i in range(len(ranks)):
        score = (
            1 / (rrf_k + ranks[i][0] + 1)
            + 1 / (rrf_k + ranks[i][1] + 1)
        )
        rrf.append((score, i))

    rrf.sort(key=lambda x: (-x[0], doc_ids[x[1]]))

    return [
        (doc_ids[idx], float(score))
        for score, idx in rrf[:top_k]
    ]