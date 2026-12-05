// import { Component, signal } from '@angular/core';
// import { RouterOutlet } from '@angular/router';

// @Component({
//   imports: [RouterOutlet],
//   selector: 'app-root',
//   styleUrl: './app.scss',
//   templateUrl: './app.html',
// })
// export class App {
//   protected readonly title = signal('runbook-ui');
// }



import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ChatMessage, Citation, DocumentInfo, RagService } from './rag.service';

type TextSegment =
  | { type: 'text'; value: string }
  | { type: 'citation'; index: number };

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit {
  private readonly ragService = inject(RagService);

  documents = signal<DocumentInfo[]>([]);
  totalChunks = signal<number>(0);
  messages = signal<ChatMessage[]>([]);
  queryInput = signal<string>('');
  selectedDoc = signal<string | null>(null);
  isStreaming = signal<boolean>(false);
  isUploading = signal<boolean>(false);

  // Evidence drawer state
  activeMessageId = signal<string | null>(null);
  selectedCitationIndex = signal<number | null>(null);

  // @filename autocomplete state
  mentionQuery = computed(() => {
    const match = this.queryInput().match(/(?:^|\s)@([\w.\-]*)$/);
    return match ? match[1].toLowerCase() : null;
  });

  filteredDocuments = computed(() => {
    const q = this.mentionQuery();
    if (q === null) return [];
    return this.documents().filter((d) => d.filename.toLowerCase().includes(q));
  });

  activeCitations = computed(() => {
    const msg = this.messages().find((m) => m.id === this.activeMessageId());
    return msg?.citations ?? [];
  });

  ngOnInit(): void {
    this.refreshDocuments();
  }

  refreshDocuments(): void {
    this.ragService.getDocuments().subscribe({
      next: (res) => {
        this.documents.set(res.documents);
        this.totalChunks.set(res.total_chunks);
      },
    });
  }

  selectMention(filename: string): void {
    this.selectedDoc.set(filename);
    const cleaned = this.queryInput().replace(/(?:^|\s)@[\w.\-]*$/, ' ').trimStart();
    this.queryInput.set(cleaned);
  }

  clearDocFilter(): void {
    this.selectedDoc.set(null);
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    if (!input.files?.length) return;

    this.isUploading.set(true);
    this.ragService.uploadDocuments(Array.from(input.files)).subscribe({
      next: () => {
        this.isUploading.set(false);
        input.value = '';
        this.refreshDocuments();
      },
      error: () => {
        this.isUploading.set(false);
        input.value = '';
      },
    });
  }

  async sendMessage(): Promise<void> {
    const rawQuery = this.queryInput().trim();
    if (!rawQuery || this.isStreaming()) return;

    const filterDoc = this.selectedDoc();
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: rawQuery,
      filterDoc,
      citations: [],
    };

    const assistantId = crypto.randomUUID();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      citations: [],
      streaming: true,
    };

    this.messages.update((prev) => [...prev, userMsg, assistantMsg]);
    this.queryInput.set('');
    this.isStreaming.set(true);
    this.activeMessageId.set(assistantId);
    this.selectedCitationIndex.set(null);

    await this.ragService.streamChat(rawQuery, filterDoc, {
      onCitations: (citations) => {
        this.updateMessage(assistantId, (msg) => ({ ...msg, citations }));
        if (citations.length > 0) {
          this.selectedCitationIndex.set(citations[0].index);
        }
      },
      onToken: (token) => {
        this.updateMessage(assistantId, (msg) => ({
          ...msg,
          content: msg.content + token,
        }));
      },
      onDone: () => {
        this.updateMessage(assistantId, (msg) => ({ ...msg, streaming: false }));
        this.isStreaming.set(false);
      },
      onError: (err) => {
        this.updateMessage(assistantId, (msg) => ({
          ...msg,
          content: `Error: ${err}`,
          streaming: false,
        }));
        this.isStreaming.set(false);
      },
    });
  }

  openCitation(message: ChatMessage, index: number): void {
    this.activeMessageId.set(message.id);
    this.selectedCitationIndex.set(index);
  }

  parseSegments(content: string): TextSegment[] {
    return content
      .split(/(\[\d+\])/g)
      .filter(Boolean)
      .map((part) => {
        const match = part.match(/^\[(\d+)\]$/);
        return match
          ? { type: 'citation', index: Number(match[1]) }
          : { type: 'text', value: part };
      });
  }

  private updateMessage(id: string, updater: (msg: ChatMessage) => ChatMessage): void {
    this.messages.update((list) => list.map((m) => (m.id === id ? updater(m) : m)));
  }
}