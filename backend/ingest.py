import pickle
import re
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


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
	splitter = RecursiveCharacterTextSplitter(
		chunk_size=CHUNK_SIZE,
		chunk_overlap=CHUNK_OVERLAP,
	)
	documents: list[str] = []
	metadatas: list[dict[str, str | int]] = []
	chunk_records: list[dict[str, str | int]] = []

	for path in sorted(DATA_DIR.iterdir()):
		if path.suffix.lower() not in {".pdf", ".md"}:
			continue

		for page_number, page_text in read_pages(path):
			for chunk_number, chunk_text in enumerate(splitter.split_text(page_text)):
				chunk_id = f"{path.name}_p{page_number}_c{chunk_number}"
				metadata = {
					"source": path.name,
					"page": page_number,
					"chunk_id": chunk_id,
				}
				documents.append(chunk_text)
				metadatas.append(metadata)
				chunk_records.append({**metadata, "text": chunk_text})

	if not documents:
		raise RuntimeError(f"No text chunks found in {DATA_DIR}")

	STORAGE_DIR.mkdir(parents=True, exist_ok=True)
	client = chromadb.PersistentClient(path=str(STORAGE_DIR / "chroma"))
	collection = client.get_or_create_collection(
		name="runbook_chunks",
		metadata={"hnsw:space": "cosine"},
	)
	collection.upsert(
		ids=[metadata["chunk_id"] for metadata in metadatas],
		documents=documents,
		metadatas=metadatas,
	)

	bm25 = BM25Okapi([tokenize(document) for document in documents])
	with (STORAGE_DIR / "bm25_index.pkl").open("wb") as index_file:
		pickle.dump({"bm25": bm25, "chunks": chunk_records}, index_file)

	print(f"Indexed {len(documents)} chunks from {len(list(DATA_DIR.iterdir()))} files")
	print(f"ChromaDB: {STORAGE_DIR / 'chroma'}")
	print(f"BM25 index: {STORAGE_DIR / 'bm25_index.pkl'}")


if __name__ == "__main__":
	main()
