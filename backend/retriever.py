import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb
from flashrank import Ranker, RerankRequest

from ingest import COLLECTION_NAME, OllamaEmbeddingFunction, STORAGE_DIR, tokenize

RRF_K = 60
CANDIDATE_POOL = 15
DEFAULT_MIN_SCORE = 0.35


class HybridRetriever:
	def __init__(self) -> None:
		chroma_client = chromadb.PersistentClient(path=str(STORAGE_DIR / "chroma"))
		self.collection = chroma_client.get_collection(
			name=COLLECTION_NAME,
			embedding_function=OllamaEmbeddingFunction(),
		)

		with (STORAGE_DIR / "bm25_index.pkl").open("rb") as index_file:
			bm25_payload = pickle.load(index_file)

		self.bm25 = bm25_payload["bm25"]
		self.chunks: list[dict[str, Any]] = bm25_payload["chunks"]
		self.chunks_by_id: dict[str, dict[str, Any]] = {
			str(c["chunk_id"]): c for c in self.chunks
		}
		self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

	@staticmethod
	def extract_doc_filter(query: str) -> tuple[str, str | None]:
		match = re.search(r"@([\w.\-]+\.(?:pdf|md))", query, flags=re.IGNORECASE)
		if not match:
			return query.strip(), None
		doc_name = match.group(1)
		cleaned_query = re.sub(
			r"@[\w.\-]+\.(?:pdf|md)", "", query, flags=re.IGNORECASE
		).strip()
		return cleaned_query or query.strip(), doc_name

	def retrieve(
		self,
		query: str,
		top_k: int = 4,
		filter_doc: str | None = None,
		min_score: float = DEFAULT_MIN_SCORE,
	) -> list[dict[str, Any]]:
		clean_query, inline_doc = self.extract_doc_filter(query)
		active_doc = filter_doc or inline_doc

		# 1. Dense vector search (ChromaDB)
		where_clause = {"source": active_doc} if active_doc else None
		vector_results = self.collection.query(
			query_texts=[clean_query],
			n_results=CANDIDATE_POOL,
			where=where_clause,
		)
		vector_ids = [str(cid) for cid in vector_results["ids"][0]]

		# 2. Sparse keyword search (BM25)
		bm25_scores = self.bm25.get_scores(tokenize(clean_query))
		scored_indices = [
			(idx, score)
			for idx, score in enumerate(bm25_scores)
			if score > 0
			and (not active_doc or self.chunks[idx]["source"] == active_doc)
		]
		scored_indices.sort(key=lambda item: item[1], reverse=True)
		bm25_ids = [
			str(self.chunks[idx]["chunk_id"])
			for idx, _ in scored_indices[:CANDIDATE_POOL]
		]

		# 3. Reciprocal Rank Fusion (RRF)
		rrf_scores: dict[str, float] = defaultdict(float)
		for rank, cid in enumerate(vector_ids, start=1):
			rrf_scores[cid] += 1.0 / (RRF_K + rank)
		for rank, cid in enumerate(bm25_ids, start=1):
			rrf_scores[cid] += 1.0 / (RRF_K + rank)

		fused_ids = sorted(
			rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
		)[:CANDIDATE_POOL]

		if not fused_ids:
			return []

		# 4. Cross-Encoder Reranking (FlashRank)
		passages = [
			{
				"id": cid,
				"text": self.chunks_by_id[cid]["text"],
				"meta": self.chunks_by_id[cid],
			}
			for cid in fused_ids
			if cid in self.chunks_by_id
		]
		reranked = self.ranker.rerank(
			RerankRequest(query=clean_query, passages=passages)
		)

		top_chunks = [
			{
				**item["meta"],
				"score": round(float(item["score"]), 4),
			}
			for item in reranked[:top_k]
		]

		# 5. Confidence threshold guardrail
		if not top_chunks or top_chunks[0]["score"] < min_score:
			return []

		return top_chunks