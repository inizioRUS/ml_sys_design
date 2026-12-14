"""One read-only search implementation shared by both RAG pipelines."""

from collections import defaultdict

from common import load_json


def rank_lists(lists):
    """Reciprocal rank fusion across queries; deterministic ties."""
    scores = defaultdict(float)
    rows = {}
    for hits in lists:
        seen = set()
        for rank, row in enumerate(hits, 1):
            key = row["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            rows[key] = row
            scores[key] += 1 / (60 + rank)
    return [rows[k] for k in sorted(rows, key=lambda k: (-scores[k], k))]


def select_context(hits, top_k, char_budget):
    # First cover distinct documents, then include additional evidence from them.
    ids = list(dict.fromkeys(r["document_id"] for r in hits))[:top_k]
    first = {}
    for r in hits:
        if r["document_id"] in ids:
            first.setdefault(r["document_id"], r["chunk_id"])
    preferred = [r for r in hits if r["chunk_id"] in first.values()]
    extra = [r for r in hits if r["document_id"] in ids and r["chunk_id"] not in first.values()]
    result = []
    for r in preferred + extra:
        if len(result) >= 20:
            break
        item = {"label": f"S{len(result) + 1}", **r}
        candidate = result + [item]
        if len(format_context(candidate)) <= char_budget:
            result.append(item)
    return ids, result


def format_context(rows):
    import json

    return json.dumps(
        [
            {
                "label": r["label"],
                "document_id": r["document_id"],
                "url": r["source_url"],
                "text": r["text"],
            }
            for r in rows
        ],
        ensure_ascii=False,
    )


class Search:
    def __init__(self, args):
        from qdrant_client import QdrantClient, models

        self.models = models
        self.args = args
        if not 1 <= args.top_k <= args.candidate_k or args.context_chars < 1000:
            raise ValueError("Invalid search limits")
        self.index = load_json(args.index)
        self.collection = self.index["collection"]
        self.client = QdrantClient(url=args.qdrant_url, timeout=60)
        if (
            self.client.count(collection_name=self.collection, exact=True).count
            != self.index["chunk_count"]
        ):
            raise ValueError("Qdrant count differs from index manifest")
        if args.mode != "bm25":
            from sentence_transformers import SentenceTransformer

            self.dense = SentenceTransformer(self.index["embedding_model"], device=args.device)
        if args.mode != "dense":
            from fastembed import SparseTextEmbedding

            self.sparse = SparseTextEmbedding(
                model_name=self.index["sparse_model"], language=self.index["sparse_language"]
            )

    def search(self, question):
        m = self.models
        args = self.args
        if args.mode != "bm25":
            text = "query: " + question
            if (
                len(self.dense.tokenizer(text, truncation=False)["input_ids"])
                > self.dense.max_seq_length
            ):
                raise ValueError("Query too long for E5")
            dense = self.dense.encode([text], normalize_embeddings=True, show_progress_bar=False)[
                0
            ].tolist()
        if args.mode != "dense":
            s = next(self.sparse.query_embed(question))
            sparse = m.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
        kwargs = {
            "collection_name": self.collection,
            "limit": args.candidate_k,
            "with_payload": True,
        }
        if args.mode == "dense":
            kwargs.update(query=dense, using="dense")
        elif args.mode == "bm25":
            kwargs.update(query=sparse, using="bm25")
        else:
            kwargs.update(
                prefetch=[
                    m.Prefetch(query=dense, using="dense", limit=args.candidate_k),
                    m.Prefetch(query=sparse, using="bm25", limit=args.candidate_k),
                ],
                query=m.FusionQuery(fusion=m.Fusion.RRF),
            )
        points = self.client.query_points(**kwargs).points
        return [dict(p.payload, score=float(p.score)) for p in points]
