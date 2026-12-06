# RAG over 3 ML papers

Ask questions about *Attention Is All You Need*, *LoRA* and *RAG* (Lewis et al.) and get answers that cite **[paper, page]**, or an honest "Not in these papers".

```
PDFs → sentence-based chunks (+ paper, page) → Gemini embeddings in Chroma → top-10 retrieve → Gemini answers with citations
```

## Example

**Q:** How many attention heads does the base Transformer use?
**A:** The base Transformer employs h = 8 parallel attention layers, or heads [Attention Is All You Need, p.5].

## Results

Five test questions with known answers. Each check asks: did retrieval return the chunk that contains the answer, and at what rank?

| Embedding model | Answer chunk in top 5 | Retrieval time |
|---|---|---|
| all-MiniLM-L6-v2 (local, free) | 3/5 | ~0.4 s |
| Gemini embedding 2 (API) | **5/5** | ~1.1 s |

## What I learned debugging it

- **The first failure:** with fixed 150-word chunks and top-5 retrieval, "how many heads?" came back "Not in these papers". The answer sat at the end of a chunk that ranked 7th.
- **The hypothesis that didn't hold:** I switched to sentence-based chunks, expecting a fix. The rank got worse (9). Chunking wasn't the bottleneck.
- **The real cause:** the small embedding model ranks paraphrases low ("how many heads" vs "h = 8 parallel attention layers"). Gemini embeddings moved that answer to rank 5 and put every test answer in the top 5, at about 3× the retrieval time.
- **Two smaller lessons:** "right page retrieved" isn't the same as "right chunk retrieved". And telling the model to say "Not in these papers" is what made the retrieval miss visible instead of hidden behind a confident answer from memory.

Full reasoning, alternatives and trade-offs: [DESIGN.md](DESIGN.md).

## How to run

1. Open `rag_pipeline.ipynb` in Google Colab.
2. Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey) and add it as a Colab secret named `GEMINI_API_KEY`.
3. Runtime → Run all. Step 6 embeds about 300 chunks with Gemini, which takes a few minutes the first time.

## Stack

Python · pypdf · Chroma · all-MiniLM-L6-v2 / Gemini embedding 2 · Gemini 3.5 Flash-Lite · Google Colab
