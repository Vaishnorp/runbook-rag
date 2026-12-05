import os
import pickle
import re
from pathlib import Path

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
COLLECTION_NAME = "runbook_chunks"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
BATCH_SIZE = 16


class OllamaEmbeddingFunction(EmbeddingFunction[Documents]):
	def __init__(
		self,
		model_name: str = "nomic-embed-text",
		base_url: str | None = None,
	) -> None:
		resolved_url = base_url or os.getenv(
			"OLLAMA_BASE_URL", "http://localhost:11434/v1"
		)
		self.client = OpenAI(api_key="ollama", base_url=resolved_url)
		self.model_name = model_name

	def __call__(self, input: Documents) -> Embeddings:
		response = self.client.embeddings.create(
			model=self.model_name,
			input=list(input),
		)
		return [item.embedding for item in response.data]


def tokenize(text: str) -> list[str]:
	return re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())


def read_pages(path: Path) -> list[tuple[int, str]]:
	if path.suffix.lower() == ".pdf":
		return [
			(page_number, page.extract_text() or "")
			for page_number, page in enumerate(PdfReader(path).pages, start=1)
		]
	if path.suffix.lower() == ".md":
		return [(1, path.read_text(encoding="utf-8"))]
	return []


def main() -> None:
	if not DATA_DIR.exists():
		raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

	splitter = RecursiveCharacterTextSplitter(
		chunk_size=CHUNK_SIZE,
		chunk_overlap=CHUNK_OVERLAP,
	)
	documents: list[str] = []
	metadatas: list[dict[str, str | int]] = []
	chunk_records: list[dict[str, str | int]] = []
	indexed_files = 0

	for path in sorted(DATA_DIR.iterdir()):
		if not path.is_file() or path.suffix.lower() not in {".pdf", ".md"}:
			continue

		indexed_files += 1
		for page_number, page_text in read_pages(path):
			if not page_text.strip():
				continue

			for chunk_number, chunk_text in enumerate(splitter.split_text(page_text)):
				cleaned_chunk = chunk_text.strip()
				if not cleaned_chunk:
					continue

				chunk_id = f"{path.name}_p{page_number}_c{chunk_number}"
				metadata: dict[str, str | int] = {
					"source": path.name,
					"page": page_number,
					"chunk_id": chunk_id,
				}
				documents.append(cleaned_chunk)
				metadatas.append(metadata)
				chunk_records.append({**metadata, "text": cleaned_chunk})

	if not documents:
		raise RuntimeError(f"No text chunks found in {DATA_DIR}")

	STORAGE_DIR.mkdir(parents=True, exist_ok=True)
	client = chromadb.PersistentClient(path=str(STORAGE_DIR / "chroma"))
	embedder = OllamaEmbeddingFunction()

	# Rebuild collection cleanly so deleted source files don't leave stale vectors
	existing = {col.name for col in client.list_collections()}
	if COLLECTION_NAME in existing:
		client.delete_collection(name=COLLECTION_NAME)

	collection = client.create_collection(
		name=COLLECTION_NAME,
		embedding_function=embedder,
		metadata={"hnsw:space": "cosine"},
	)

	for start in range(0, len(documents), BATCH_SIZE):
		end = start + BATCH_SIZE
		collection.upsert(
			ids=[str(m["chunk_id"]) for m in metadatas[start:end]],
			documents=documents[start:end],
			metadatas=metadatas[start:end],
		)

	bm25 = BM25Okapi([tokenize(document) for document in documents])
	with (STORAGE_DIR / "bm25_index.pkl").open("wb") as index_file:
		pickle.dump({"bm25": bm25, "chunks": chunk_records}, index_file)

	print(f"Indexed {len(documents)} chunks from {indexed_files} files")
	print(f"ChromaDB: {STORAGE_DIR / 'chroma'}")
	print(f"BM25 index: {STORAGE_DIR / 'bm25_index.pkl'}")


if __name__ == "__main__":
	main()
