import asyncio
import json
from collections import defaultdict
from pathlib import Path

import chromadb
import instructor
from openai import AsyncOpenAI, OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, Faithfulness

from ingest import COLLECTION_NAME, OllamaEmbeddingFunction, STORAGE_DIR

from retriever import HybridRetriever


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "eval_dataset.json"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
CHAT_MODEL = "llama3.2"
EVALUATOR_MODEL = "qwen2.5:7b"

# Writes an Answer (generate_answer): It passes the question and those 4 chunks to llama3.2. If the answer isn't in those 4 chunks, llama3.2 is instructed to reply "Insufficient context." instead of making something up.
def generate_answer(client: OpenAI, question: str, contexts: list[str]) -> str:
	context_block = "\n\n---\n\n".join(contexts)
	response = client.chat.completions.create(
		model=CHAT_MODEL,
		temperature=0.0,
		messages=[
			# {
			# 	"role": "system",
			# 	"content": (
			# 		"Answer the question using ONLY the provided context. "
			# 		"If the context lacks the answer, say 'Insufficient context.'"
			# 	),
			# },
            {
				"role": "system",
				"content": (
					"You are a technical documentation assistant. Answer using ONLY facts "
					"explicitly stated in the Context below. Do NOT add outside knowledge, "
					"commands, or examples not present in the Context. Keep answers concise "
					"and strictly grounded. If the Context lacks the answer, reply only: "
					"'Insufficient context.'"
				),
			},
			{
				"role": "user",
				"content": f"Context:\n{context_block}\n\nQuestion: {question}",
			},
		],
	)
	return response.choices[0].message.content or ""


# Checks the Bookshelf (validate_sources): Before starting, it verifies that every PDF listed in your answer key is actually saved inside ChromaDB so the test doesn't fail over a missing file.
def validate_sources(collection: chromadb.Collection, dataset_rows: list[dict]) -> None:
	stored = collection.get(include=["metadatas"])
	indexed_files = {str(m["source"]) for m in (stored["metadatas"] or [])}
	missing_files = {
		row["source_file"]
		for row in dataset_rows
		if row["source_file"] not in indexed_files
	}
	if missing_files:
		raise ValueError(
			f"These source_file entries in eval_dataset.json are not in ChromaDB: "
			f"{sorted(missing_files)}\nIndexed files found: {sorted(indexed_files)}"
		)


async def evaluate_pipeline() -> None:
	dataset_rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
	print(f"Loaded {len(dataset_rows)} evaluation questions.", flush=True)

	# Legacy vector-only setup, kept here as a reference. HybridRetriever is used below.
	# chroma_client = chromadb.PersistentClient(path=str(STORAGE_DIR / "chroma"))
	# collection = chroma_client.get_collection(
	# 	name=COLLECTION_NAME,
	# 	embedding_function=OllamaEmbeddingFunction(),
	# )

	print("Initializing hybrid retriever...", flush=True)
	retriever = HybridRetriever()
	print("Validating indexed source files...", flush=True)
	validate_sources(retriever.collection, dataset_rows)

	print("Initializing Ollama evaluators...", flush=True)
	sync_llm = OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)
	async_llm = AsyncOpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)
	evaluator_llm = llm_factory(
		EVALUATOR_MODEL,
		provider="openai",
		client=async_llm,
        mode=instructor.Mode.MD_JSON,
	)

	precision_scorer = ContextPrecision(llm=evaluator_llm)
	faithfulness_scorer = Faithfulness(llm=evaluator_llm)
	print("Starting evaluation...", flush=True)

	hits = 0
	reciprocal_ranks: list[float] = []
	precision_scores: list[float] = []
	faithfulness_scores: list[float] = []
	missed_ids: list[str] = []
	category_stats: dict[str, dict[str, list[float]]] = defaultdict(
		lambda: {"hit": [], "precision": [], "faithfulness": []}
	)

	for idx, row in enumerate(dataset_rows, start=1):
		qid = row["id"]
		question = row["question"]
		ground_truth = row["ground_truth"]
		expected_source = row["source_file"]
		category = row.get("category", "uncategorized")

		print(f"[{idx}/{len(dataset_rows)}] {qid} | Retrieving contexts...", flush=True)
		# Legacy vector-only retrieval, retained for comparison:
		# results = collection.query(query_texts=[question], n_results=4)
		# contexts = results["documents"][0]
		# metadatas = results["metadatas"][0]
		# sources = [str(m["source"]) for m in metadatas]
		retrieved_chunks = retriever.retrieve(question, top_k=4, min_score=0.0)
		contexts = [str(chunk["text"]) for chunk in retrieved_chunks]
		sources = [str(chunk["source"]) for chunk in retrieved_chunks]

		# Deterministic Hit Rate@4 and MRR
		if expected_source in sources:
			hits += 1
			rank = sources.index(expected_source) + 1
			reciprocal_ranks.append(1.0 / rank)
			category_stats[category]["hit"].append(1.0)
		else:
			reciprocal_ranks.append(0.0)
			missed_ids.append(qid)
			category_stats[category]["hit"].append(0.0)

		print(f"[{idx}/{len(dataset_rows)}] {qid} | Generating answer...", flush=True)
		answer = generate_answer(sync_llm, question, contexts)

		print(f"[{idx}/{len(dataset_rows)}] {qid} | Scoring context precision...", flush=True)
		p_res = await precision_scorer.ascore(
			user_input=question,
			reference=ground_truth,
			retrieved_contexts=contexts,
		)
		print(f"[{idx}/{len(dataset_rows)}] {qid} | Scoring faithfulness...", flush=True)
		f_res = await faithfulness_scorer.ascore(
			user_input=question,
			response=answer,
			retrieved_contexts=contexts,
		)

		p_val = float(p_res.value)
		f_val = float(f_res.value)
		precision_scores.append(p_val)
		faithfulness_scores.append(f_val)
		category_stats[category]["precision"].append(p_val)
		category_stats[category]["faithfulness"].append(f_val)

		print(
			f"[{idx}/{len(dataset_rows)}] {qid} | "
			f"Hit: {expected_source in sources} | "
			f"Precision: {p_val:.2f} | Faithfulness: {f_val:.2f}",
			flush=True,
		)

	total = len(dataset_rows)
	print("\n=== HYBRID RETRIEVAL SUMMARY ===")
	print(f"Total Questions:   {total}")
	print(f"Hit Rate@4:        {hits / total:.2%}")
	print(f"MRR:               {sum(reciprocal_ranks) / total:.3f}")
	print(f"Context Precision: {sum(precision_scores) / total:.3f}")
	print(f"Faithfulness:      {sum(faithfulness_scores) / total:.3f}")
	print(f"Missed IDs:        {missed_ids}")

	print("\n=== BREAKDOWN BY CATEGORY ===")
	for cat, stats in sorted(category_stats.items()):
		n = len(stats["hit"])
		print(
			f"- {cat} (n={n}): "
			f"Hit@4={sum(stats['hit']) / n:.0%}, "
			f"Precision={sum(stats['precision']) / n:.3f}, "
			f"Faithfulness={sum(stats['faithfulness']) / n:.3f}"
		)


if __name__ == "__main__":
	asyncio.run(evaluate_pipeline())




# Think of this script as an automated teacher grading an open-book exam for your AI.

# Before you improve your search system (like adding hybrid search or reranking), this script tests how well your basic setup performs right now so you have a "before" score to compare against later.

# The 3 Players in the Script
# The Textbook (ChromaDB): Holds all your downloaded PDFs and Markdown guides broken into small chunks.

# The Student (llama3.2): Takes the test. It is told: "Answer using ONLY the 4 paragraphs handed to you. Do not guess."

# The Teacher (qwen2.5:7b + RAGAS): Grades the exam using your answer key (eval_dataset.json). You use a larger 7B model as the teacher because grading requires strict, careful reasoning.


# What the Script Does Step-by-Step
# Checks the Bookshelf (validate_sources): Before starting, it verifies that every PDF listed in your answer key is actually saved inside ChromaDB so the test doesn't fail over a missing file.

# Finds the Top 4 Paragraphs (collection.query): For each question in eval_dataset.json, it runs a basic search in ChromaDB and grabs the 4 closest matching chunks of text.

# Writes an Answer (generate_answer): It passes the question and those 4 chunks to llama3.2. If the answer isn't in those 4 chunks, llama3.2 is instructed to reply "Insufficient context." instead of making something up.

# Grades Both the Search and the Answer: The script scores how well the search found the right text, and qwen2.5:7b grades how well llama3.2 answered.

# Prints a Report Card: At the end, it prints your average scores, lists the exact question IDs where search failed (Missed IDs), and breaks down grades by topic (Kubernetes, Docker, FastAPI, Incident Management).

# What the 4 Final Scores Mean
# Hit Rate@4 (Did we grab the right PDF?): Out of all your questions, what percentage of the time did the correct document show up anywhere in the top 4 search results?

# MRR (Was it at the very top?): Gives full points (1.0) if the right document was the #1 search result, fewer points (0.5, 0.33, 0.25) if it was buried at #2, #3, or #4, and 0 if it was missed completely.

# Context Precision (Was the search noisy?): The teacher (qwen2.5:7b) checks whether the truly helpful chunks were ranked at the top of the 4 results, rather than buried underneath irrelevant paragraphs.

# Faithfulness (Did the AI hallucinate?): The teacher compares llama3.2's answer against the 4 chunks to verify that every single fact in the answer actually came from the text—catching any made-up details.
