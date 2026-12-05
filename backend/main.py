import json
import os
from collections import Counter
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

import ingest
from retriever import DEFAULT_MIN_SCORE, HybridRetriever

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
CHAT_MODEL = "llama3.2"

app = FastAPI(title="Engineering Runbook & Architecture RAG API")

app.add_middleware(
	CORSMiddleware,
	allow_origins=["http://localhost:4200"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

retriever = HybridRetriever()
llm_client = AsyncOpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)


class ChatRequest(BaseModel):
	query: str = Field(..., min_length=1)
	filter_doc: str | None = None
	top_k: int = Field(default=4, ge=1, le=8)


def sse_event(payload: dict[str, Any]) -> str:
	return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
	counts = Counter(str(chunk["source"]) for chunk in retriever.chunks)
	documents = [
		{"filename": name, "chunk_count": count}
		for name, count in sorted(counts.items())
	]
	return {"documents": documents, "total_chunks": len(retriever.chunks)}


@app.post("/api/ingest")
async def upload_and_ingest(files: list[UploadFile] = File(...)) -> dict[str, Any]:
	global retriever
	saved_files: list[str] = []
	ingest.DATA_DIR.mkdir(parents=True, exist_ok=True)

	for upload in files:
		if not upload.filename:
			continue
		suffix = Path(upload.filename).suffix.lower()
		if suffix not in {".pdf", ".md"}:
			raise HTTPException(
				status_code=400,
				detail=f"Unsupported file type '{suffix}'. Only .pdf and .md are allowed.",
			)

		safe_name = Path(upload.filename).name
		dest_path = ingest.DATA_DIR / safe_name
		dest_path.write_bytes(await upload.read())
		saved_files.append(safe_name)

	if not saved_files:
		raise HTTPException(status_code=400, detail="No valid files uploaded.")

	# Rebuild ChromaDB + BM25 indexes and reload in-memory retriever
	ingest.main()
	retriever = HybridRetriever()

	return {
		"ingested_files": saved_files,
		"total_chunks": len(retriever.chunks),
	}


async def stream_rag_response(request: ChatRequest) -> AsyncGenerator[str, None]:
	chunks = retriever.retrieve(
		query=request.query,
		top_k=request.top_k,
		filter_doc=request.filter_doc,
		min_score=DEFAULT_MIN_SCORE,
	)

	citations = [
		{
			"index": idx,
			"chunk_id": chunk["chunk_id"],
			"source": chunk["source"],
			"page": chunk["page"],
			"score": chunk["score"],
			"text": chunk["text"],
		}
		for idx, chunk in enumerate(chunks, start=1)
	]

	# 1. Send retrieved citations first so the UI can render source badges immediately
	yield sse_event({"type": "citations", "citations": citations})

	# 2. Short-circuit if nothing cleared the FlashRank confidence threshold
	if not citations:
		yield sse_event(
			{
				"type": "token",
				"content": "No relevant documentation found in the indexed runbooks.",
			}
		)
		yield "data: [DONE]\n\n"
		return

	context_blocks = [
		f"[{c['index']}] ({c['source']}, p.{c['page']}):\n{c['text']}"
		for c in citations
	]
	system_prompt = (
		"You are a technical runbook assistant. Answer using ONLY facts explicitly "
		"present in the numbered Context blocks below. Cite sources inline using "
		"bracketed numbers like [1] or [2] immediately after each claim. "
		"Do NOT invent commands or add outside knowledge. If the context does not "
		"contain the answer, say 'No relevant documentation found in the indexed runbooks.'"
	)

	stream = await llm_client.chat.completions.create(
		model=CHAT_MODEL,
		temperature=0.0,
		stream=True,
		messages=[
			{"role": "system", "content": system_prompt},
			{
				"role": "user",
				"content": f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {request.query}",
			},
		],
	)

	async for part in stream:
		delta = part.choices[0].delta.content
		if delta:
			yield sse_event({"type": "token", "content": delta})

	yield "data: [DONE]\n\n"


@app.post("/api/chat")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
	return StreamingResponse(
		stream_rag_response(request),
		media_type="text/event-stream",
		headers={
			"Cache-Control": "no-cache",
			"X-Accel-Buffering": "no",
			"Connection": "keep-alive",
		},
	)