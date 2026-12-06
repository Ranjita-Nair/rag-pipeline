# Design doc: RAG Q&A over three ML papers

**Status:** v3, working · **Code:** [`rag_pipeline.ipynb`](rag_pipeline.ipynb)

## 1. Context and scope

I want to ask questions about three ML papers and get answers I can trust: each claim should cite the paper and page it came from, and when the papers don't contain the answer, the system should say so instead of guessing.

The papers are *Attention Is All You Need* (Vaswani et al., 2017), *LoRA* (Hu et al., 2021) and *Retrieval-Augmented Generation* (Lewis et al., 2020). The system is a single Colab notebook with one user: me. It's a learning project, and it's also a small, honest baseline to grow from.

## 2. Goals and non-goals

**Goals**
- Answer factual questions about the three papers, citing `[paper, p.N]` for every claim.
- Say "Not in these papers" when the retrieved text doesn't contain the answer.
- Keep each stage (load, chunk, embed, retrieve, generate) small enough to inspect and test on its own.
- Measure retrieval quality with known-answer test questions, not by eyeballing.

**Non-goals**
- No UI. The notebook is the interface.
- No fine-tuning of any model.
- No multi-user, production serving or papers beyond these three.
- No framework (LangChain, LlamaIndex), so every step stays visible.

## 3. The design

```mermaid
flowchart LR
    A[3 arXiv PDFs] --> B[Text per page<br/>pypdf]
    B --> C[Sentence-based chunks<br/>~150 words, 2-sentence overlap<br/>+ paper, page]
    C --> D[Embeddings in Chroma<br/>Gemini embedding 2]
    Q[Question] --> E[Top-10 retrieve]
    D --> E
    E --> F[Gemini 3.5 Flash-Lite<br/>answer only from context,<br/>cite paper, page]
    F --> G[Answer + citations]
```

1. **Load per page.** Each PDF is read page by page, so every chunk knows its exact page and citations can't be wrong about location.
2. **Chunk on sentence boundaries.** Whole sentences are packed into chunks of up to about 150 words, and each chunk repeats the previous one's last two sentences. Result: 291 chunks, each tagged `{paper, page}`.
3. **Embed and store.** Chunks are embedded with `gemini-embedding-2` and stored in a persistent Chroma collection with their metadata.
4. **Retrieve.** The question is embedded the same way, and the 10 nearest chunks are returned.
5. **Generate.** The chunks are passed to `gemini-3.5-flash-lite`, each labelled `[paper, p.N]`, with the instruction: answer only from this context, cite every claim, and say "Not in these papers" if the answer isn't there.

The API key lives in Colab Secrets and never appears in the notebook.

## 4. Alternatives considered

**Chroma vs FAISS.** Chroma stores `{paper, page}` next to every vector and saves to disk, so citations come for free. FAISS is a faster search library but leaves metadata and persistence to me. At about 300 chunks speed doesn't matter, so simplicity won.

**Chunking: fixed-size (v1) vs sentence-based (v2).** v1 cut every 150 words with a 30-word overlap. On "How many attention heads does the base Transformer use?", the answer ("h = 8 parallel attention layers, or heads") sat at the tail of a chunk about something else and ranked 7th, so top-5 retrieval missed it and the model said "Not in these papers". I expected sentence chunks to fix this. They didn't: the rank went to 9. **Chunking wasn't the bottleneck.** I kept v2 anyway because it never splits a sentence, which makes chunks easier to read and cite.

**Chunk size: ~150 words.** The default MiniLM embedding model reads only about 256 tokens and silently drops the rest. 150 words (about 200 tokens) keeps every chunk fully embedded. Smaller chunks would match more precisely but split ideas apart; bigger ones would dilute the match and send more unneeded text to the LLM.

**Embeddings: all-MiniLM-L6-v2 vs Gemini embedding 2.** I tested both on the same v2 chunks with 5 known-answer questions (section 5). Gemini put the answer chunk in the top 5 for **5/5** questions vs **3/5** for MiniLM, and was never worse on any question. The gap appeared on paraphrased questions: "how many heads" vs the paper's "h = 8 parallel attention layers" went from rank 9 to 5, and "what does LoRA freeze" went from rank 6 to 2. The cost is about 3× slower retrieval (~1.1 s vs ~0.4 s) and one API call per chunk to index. **Chose Gemini embedding 2:** for a single user, an extra second is worth retrieving the right evidence, and real questions are usually paraphrases.

**Top-k: 5 vs 10.** With MiniLM, k=5 missed two of five answers; k=10 caught them, but also pulled in irrelevant chunks (LoRA passages and figure captions for a Transformer question), which means more tokens per call. With Gemini embeddings every answer ranked ≤ 5. I kept k=10 as a safety margin, since the extra chunks cost little at this scale.

**LLM: Gemini 2.5 Flash vs 3.5 Flash-Lite.** 2.5 Flash is no longer offered to new API keys, so the choice was made for me. Flash-Lite answers in about 0.6–2 s, which is plenty for short, cited answers.

## 5. Cross-cutting concerns

**Correctness.** Five test questions, each with the page and an exact snippet of the answer text. The test checks two separate things:
- **Retrieval:** did a retrieved chunk contain the snippet, and at what rank? I check the *chunk*, not just the page: in v1 the right page came back at rank 1, but in a chunk that started just after the answer.
- **Generation:** is Gemini's answer right and correctly cited? I judge this by reading the answer against the paper.

| Question | Answer text | MiniLM rank | Gemini rank |
|---|---|---|---|
| How many attention heads does the base Transformer use? | h = 8 (Attention, p.5) | 9 | 5 |
| How many identical layers are in the Transformer encoder? | N = 6 (Attention, p.3) | 1 | 1 |
| What is the output dimension d_model? | dmodel = 512 (Attention, p.3) | 1 | 1 |
| Which parts does LoRA adapt, and which does it freeze? | freeze the MLP modules (LoRA, p.5) | 6 | 2 |
| Which self-attention weight matrices can LoRA adapt? | Wq, Wk, Wv, Wo (LoRA, p.5) | 2 | 1 |
| **Answer chunk in top 5** | | **3/5** | **5/5** |

The "Not in these papers" instruction proved its worth: when retrieval missed, the model said so instead of answering "8" from its own memory. That's how the retrieval failure became visible at all.

**Latency.** Per question: retrieval ~1.1 s with Gemini embeddings (~0.4 s with MiniLM), generation ~0.6–2 s.

**Cost.** Per question: one embedding call and one generation call, within the Gemini free tier. Indexing: 291 embedding calls, once. `gemini-embedding-2` is multimodal and returns one vector for a list of texts, so each chunk needs its own call, with retries on rate limits (HTTP 429).

**Known limits.**
- Five test questions is a small sample: enough to pick a direction, not to make a general claim.
- PDF extraction keeps ligatures such as "ﬁ", which can break exact-text matching.
- Figure captions and references become chunks too, and add noise.
- The papers are downloaded from arXiv on every fresh run.

## 6. Next steps

- Grow the test set to about 20 questions, including some about the RAG paper and some that should return "Not in these papers".
- Try a re-ranker: retrieve 20 chunks, re-score them with a cross-encoder and keep the top 5.
- Try hybrid search (keyword + embeddings) for exact terms like "dmodel".
- Compare `gemini-embedding-001`, which is text-only and can batch.
