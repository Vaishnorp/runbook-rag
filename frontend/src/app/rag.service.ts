import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface DocumentInfo {
  filename: string;
  chunk_count: number;
}

export interface Citation {
  index: number;
  chunk_id: string;
  source: string;
  page: number;
  score: number;
  text: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  filterDoc?: string | null;
  citations: Citation[];
  streaming?: boolean;
}

@Injectable({ providedIn: 'root' })
export class RagService {
  private readonly http = inject(HttpClient);

  getDocuments(): Observable<{ documents: DocumentInfo[]; total_chunks: number }> {
    return this.http.get<{ documents: DocumentInfo[]; total_chunks: number }>('/api/documents');
  }

  uploadDocuments(files: File[]): Observable<{ ingested_files: string[]; total_chunks: number }> {
    const formData = new FormData();
    files.forEach((file) => formData.append('files', file));
    return this.http.post<{ ingested_files: string[]; total_chunks: number }>('/api/ingest', formData);
  }

  async streamChat(
    query: string,
    filterDoc: string | null,
    handlers: {
      onCitations: (citations: Citation[]) => void;
      onToken: (token: string) => void;
      onDone: () => void;
      onError: (err: string) => void;
    }
  ): Promise<void> {
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, filter_doc: filterDoc, top_k: 4 }),
      });

      if (!response.ok || !response.body) {
        handlers.onError(`Server returned HTTP ${response.status}`);
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() ?? '';

        for (const rawEvent of events) {
          const line = rawEvent.trim();
          if (!line.startsWith('data: ')) continue;

          const data = line.slice(6);
          if (data === '[DONE]') {
            handlers.onDone();
            return;
          }

          const payload = JSON.parse(data);
          if (payload.type === 'citations') {
            handlers.onCitations(payload.citations);
          } else if (payload.type === 'token') {
            handlers.onToken(payload.content);
          }
        }
      }
      handlers.onDone();
    } catch (error) {
      handlers.onError(error instanceof Error ? error.message : 'Streaming connection failed');
    }
  }
}