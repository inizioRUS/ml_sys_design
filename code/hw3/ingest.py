"""Stage 2: local E5 + Qdrant/bm25 embeddings; upload to a fresh collection."""

import argparse
import os
from pathlib import Path

from common import WORK, jsonl, load_json, save_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks", type=Path, default=WORK / "chunks.jsonl")
    p.add_argument("--output", type=Path, default=WORK / "index.json")
    p.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    p.add_argument("--collection", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    m = load_json(args.chunks.with_suffix(".manifest.json"))
    if sha256(args.chunks) != m["chunks_sha256"]:
        raise ValueError("Chunk checksum mismatch")
    rows = list(jsonl(args.chunks))
    if len(rows) != m["chunk_count"] or {r["article_id"] for r in rows} != set(
        m["corpus_article_ids"]
    ):
        raise ValueError("Chunk manifest count/ID mismatch")
    if len({r["chunk_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate chunk ID")
    from fastembed import SparseTextEmbedding
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    q = QdrantClient(url=args.qdrant_url, timeout=60)
    name = args.collection or f"hw3_{m['chunks_sha256'][:12]}"
    if q.collection_exists(name):
        raise ValueError(
            f"Collection {name} already exists. Use existing index.json or another --collection. No deletion performed."
        )
    model = SentenceTransformer(m["embedding_model"], device=args.device)
    sparse = SparseTextEmbedding(model_name="Qdrant/bm25", language="russian")
    dim = model.get_sentence_embedding_dimension()
    if dim != 1024:
        raise ValueError(f"Expected E5 dimension 1024, got {dim}")
    q.create_collection(
        collection_name=name,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        texts = [r["text"] for r in batch]
        inputs = ["passage: " + t for t in texts]
        if any(
            len(x) > model.max_seq_length
            for x in model.tokenizer(inputs, truncation=False)["input_ids"]
        ):
            raise ValueError("Chunk would be truncated by embedding model")
        dense = model.encode(
            inputs, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        bm25 = list(sparse.embed(texts))
        points = [
            models.PointStruct(
                id=r["chunk_id"],
                payload=r,
                vector={
                    "dense": d,
                    "bm25": models.SparseVector(
                        indices=s.indices.tolist(), values=s.values.tolist()
                    ),
                },
            )
            for r, d, s in zip(batch, dense, bm25, strict=True)
        ]
        q.upsert(collection_name=name, points=points, wait=True)
        print(f"{min(i + len(batch), len(rows))}/{len(rows)} chunks", flush=True)
    actual = q.count(collection_name=name, exact=True).count
    if actual != len(rows):
        raise ValueError(f"Expected {len(rows)} points, got {actual}")
    save_json(
        args.output,
        {
            **m,
            "collection": name,
            "embedding_dim": dim,
            "sparse_model": "Qdrant/bm25",
            "sparse_language": "russian",
        },
    )
    print(f"Indexed {actual} chunks into {name}; {args.output}")


if __name__ == "__main__":
    main()
