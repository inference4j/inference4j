# Semantic Search

Build a semantic search pipeline using text embeddings and cross-encoder reranking. inference4j provides two complementary kinds of model: `SentenceTransformerEmbedder` for fast retrieval, and a cross-encoder reranker for precision: `MiniLMSearchReranker` (English, small) or `BgeSearchReranker` (multilingual).

## Quick example — embeddings

```java
try (var embedder = SentenceTransformerEmbedder.builder()
        .modelId("inference4j/all-MiniLM-L6-v2").build()) {
    float[] embedding = embedder.encode("Hello, world!");
}
```

## Quick example — reranking

```java
try (var reranker = MiniLMSearchReranker.builder().build()) {
    float score = reranker.score("What is Java?", "Java is a programming language.");
}
```

## Quick example — multilingual reranking

```java
try (var reranker = BgeSearchReranker.builder().build()) {
    float[] scores = reranker.scoreBatch("What is Java?", List.of(
            "Java is a programming language.",
            "Java ist eine Programmiersprache.",
            "The weather is nice today."));   // [0.9995, 0.9992, 0.00002]
}
```

## Full search pipeline

A typical semantic search pipeline uses embeddings for fast candidate retrieval, then a cross-encoder reranker for precision scoring of the top results.

```java
import io.github.inference4j.nlp.SentenceTransformerEmbedder;
import io.github.inference4j.nlp.MiniLMSearchReranker;

public class SemanticSearch {
    public static void main(String[] args) {
        String query = "How do I handle errors in Java?";
        List<String> documents = List.of(
            "Java uses try-catch blocks for exception handling.",
            "Python decorators are a powerful feature.",
            "Error handling in Java includes checked and unchecked exceptions.",
            "The Java Stream API provides functional operations on collections."
        );

        // Stage 1: Embed and retrieve candidates by cosine similarity
        try (var embedder = SentenceTransformerEmbedder.builder()
                .modelId("inference4j/all-MiniLM-L6-v2").build()) {

            float[] queryEmbedding = embedder.encode(query);
            List<float[]> docEmbeddings = embedder.encodeBatch(documents);

            // Rank by cosine similarity (your own similarity function)
            // ...
        }

        // Stage 2: Rerank top candidates with cross-encoder
        try (var reranker = MiniLMSearchReranker.builder().build()) {
            float[] scores = reranker.scoreBatch(query, documents);

            for (int i = 0; i < documents.size(); i++) {
                System.out.printf("%.4f  %s%n", scores[i], documents.get(i));
            }
        }
    }
}
```

## Choosing a reranker

Both rerankers implement `SearchReranker` and return a relevance score from 0 to 1, so they can be swapped without changing the calling code.

| Wrapper | Factory | Model | Download | Languages | Short pair | ~500-token pair |
|---------|---------|-------|----------|-----------|------------|-----------------|
| `MiniLMSearchReranker` | `builder()` | `inference4j/ms-marco-MiniLM-L-6-v2` | ~90 MB | English | 1.1 ms | 16 ms |
| `BgeSearchReranker` | `int8()`, `builder()` | `inference4j/bge-reranker-v2-m3` | ~590 MB | 100+ | 12 ms | 206 ms |
| `BgeSearchReranker` | `fp16()` | `inference4j/bge-reranker-v2-m3-fp16` | ~1.15 GB | 100+ | 16 ms | 237 ms |

Latency is per query–document pair, one pair per run, on an Apple M4 Pro CPU with 4 ONNX Runtime threads. Reranking 20 retrieved chunks of about 500 tokens therefore takes about 0.3 s with MiniLM and about 4 s with bge-reranker-v2-m3.

- **`MiniLMSearchReranker`** (ms-marco-MiniLM-L-6-v2, 22M parameters) is trained on English MS MARCO passages. Use it for English content when latency matters.
- **`BgeSearchReranker`** ([bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), 568M parameters, XLM-RoBERTa) scores pairs in over 100 languages, including a query in one language against a document in another. Use it for non-English or mixed-language content, and when ranking quality matters more than latency. It also scores long passages well: see [Reranking long documents](#reranking-long-documents-maxp).

`BgeSearchReranker` has two presets, both Apache-2.0:

| Preset | Weights | Difference from the original model (logit) | Ranking |
|--------|---------|--------------------------------------------|---------|
| `int8()` (default) | int8, dynamically quantized | up to 0.41 (score: up to 0.03) | same as the original on every test query |
| `fp16()` | half precision | up to 0.005 (score: up to 0.0006) | same as the original on every test query |

These were measured on 31 query–passage pairs in English, Portuguese, German, Chinese and Japanese, against the original fp32 model in PyTorch. Choose `fp16()` when the scores themselves matter, for example when you compare them to a fixed threshold; for ranking, `int8()` gives the same order at half the size and is slightly faster.

## Embedder builder options

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | — (required) | HuggingFace model ID |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config |
| `.tokenizer(Tokenizer)` | `Tokenizer` | auto-loaded `WordPieceTokenizer` | Custom tokenizer |
| `.poolingStrategy(PoolingStrategy)` | `PoolingStrategy` | `MEAN` | Pooling method: `CLS`, `MEAN`, or `MAX` |
| `.normalize()` | — | disabled | Enables L2 normalization of output embeddings |
| `.textPrefix(String)` | `String` | `null` | Text prefix to prepend before encoding. `encode(String, String)` and `encodeBatch(List, String)` override it per call |
| `.maxLength(int)` | `int` | `512` | Maximum token sequence length |
| `.truncation(TruncationPolicy)` | `TruncationPolicy` | `TRUNCATE` | Input longer than the token limit: `TRUNCATE` keeps the first tokens and logs a warning, `FAIL` throws `InputTooLongException`. See [Input length](../reference/configuration.md#input-length) |
| `.stride(int)` | `int` | off | Embed input longer than `maxLength` in full: windows sharing this many tokens (`0` = consecutive chunks), averaged by the tokens each covers |
| `.dimensions(int)` | `int` | off (full size) | Matryoshka truncation: keep the first N values, re-normalized when `.normalize()` is on. Only for models trained for it (nomic-embed-text-v1.5) |

## Reranker builder options

### MiniLMSearchReranker

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | `inference4j/ms-marco-MiniLM-L-6-v2` | HuggingFace model ID |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config |
| `.tokenizer(Tokenizer)` | `Tokenizer` | auto-loaded `WordPieceTokenizer` | Custom tokenizer |
| `.maxLength(int)` | `int` | `512` | Maximum token sequence length |
| `.truncation(TruncationPolicy)` | `TruncationPolicy` | `TRUNCATE` | Input longer than the token limit: `TRUNCATE` keeps the first tokens and logs a warning, `FAIL` throws `InputTooLongException`. See [Input length](../reference/configuration.md#input-length) |
| `.stride(int)` | `int` | off | Score documents longer than `maxLength` with MaxP: passages sharing this many tokens, each scored with the full query; the highest score wins |

### BgeSearchReranker

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | `inference4j/bge-reranker-v2-m3` | HuggingFace model ID; `int8()` and `fp16()` set it |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config |
| `.maxLength(int)` | `int` | `512` | Maximum tokens per model run, query, document and special tokens included (at least 16). The model accepts up to 8192, at a cost in speed and memory |
| `.truncation(TruncationPolicy)` | `TruncationPolicy` | `TRUNCATE` | Query or document longer than its share of `maxLength`: `TRUNCATE` keeps the first tokens and logs a warning, `FAIL` throws `InputTooLongException` |
| `.stride(int)` | `int` | off | Score documents longer than `maxLength` with MaxP, as above |
| `.batchSize(int)` | `int` | `1` | Most documents (or passages) per model run in `scoreBatch`, padded to the longest |

With the int8 weights, activations are quantized per model run, so a document's score shifts slightly (by up to about 0.04) with the other documents in its batch. The default `batchSize(1)` keeps every score independent of the rest of the batch; on CPU a larger batch is only about 10% faster. With `fp16()` the shift is negligible.

## Input length

| Task | Limit | When exceeded | Long-input strategies |
|------|-------|---------------|-----------------------|
| Embedder | `maxLength` tokens (512 by default) | Truncated with a warning (default), or rejected with `.truncation(TruncationPolicy.FAIL)` | `.stride(int)`: windows averaged into one vector |
| `MiniLMSearchReranker` | `maxLength` tokens (512 by default) for query and document combined; the longer one is shortened first | Truncated with a warning (default), or rejected with `.truncation(TruncationPolicy.FAIL)` | `.stride(int)`: MaxP over passages |
| `BgeSearchReranker` | `maxLength` tokens (512 by default) for query and document combined; the query keeps at most three quarters, as in FlagEmbedding, and the document gets the rest | Truncated with a warning (default), or rejected with `.truncation(TruncationPolicy.FAIL)` | `.stride(int)`: MaxP over passages |

An embedding of a truncated text only represents its beginning. There are two ways to cover long documents:

- **Split documents into chunks before embedding** (for example with a document splitter), and store one vector per chunk. This retrieves best: every passage keeps its own vector.
- **Use `.stride(int)`** when you need exactly one vector per document. The text is split into windows, each window is embedded, and the vectors are averaged, weighted by the tokens each window covers. This matches what LangChain4j's in-process embedding models do.

```java
try (var embedder = SentenceTransformerEmbedder.builder()
        .modelId("inference4j/all-MiniLM-L6-v2")
        .normalize()
        .stride(0)          // consecutive chunks; use e.g. 64 for overlapping windows
        .build()) {
    float[] documentVector = embedder.encode(longDocument);
}
```

An averaged vector represents each part of the document in proportion to its length. A topic covered by one sentence in a long document carries little weight, which is why chunking is usually better for search. In a test with about 550 tokens about baking followed by about 250 about whales, a query about whales scored 0.04 cosine similarity against the truncated embedding and 0.21 against the averaged one.

### Reranking long documents (MaxP)

With `.stride(int)`, a document too long for one pass is split into passages, each passage is scored together with the full query, and the highest passage score is the document's score. This is the established "MaxP" technique.

```java
try (var reranker = MiniLMSearchReranker.builder()
        .maxLength(128)
        .stride(32)
        .build()) {
    float score = reranker.score("How many people live in Berlin?", longDocument);
}
```

!!! warning "Keep passages short"
    `ms-marco-MiniLM-L-6-v2` was trained on short MS MARCO passages, and a relevant sentence carries less weight the more unrelated text surrounds it. To measure this, we appended the sentence *"Berlin has a population of about 3.7 million people…"* to the end of 10 real news articles (each over 520 tokens), and scored them for the query *"How many people live in Berlin?"*:

    | Setting | Mean score |
    |---|---|
    | No windowing (truncates at 512) | 0.000 |
    | `stride(128)` with the default `maxLength(512)` | 0.076 |
    | `maxLength(256).stride(64)` | 0.001 |
    | **`maxLength(128).stride(32)`** | **0.962** (lowest 0.872) |
    | The same articles without the sentence, MaxP | 0.000 |

    Use `maxLength(128).stride(32)` for MaxP. The effect also applies without MaxP: when reranking retrieved chunks, shorter chunks (around 100–150 tokens) let a relevant passage stand out. With varied text, the drop is gradual: the same sentence preceded by about 150 to 240 tokens of other text still scored 0.80–0.92 on its own.

`BgeSearchReranker` is less sensitive to passage length. With the same Berlin sentence after about 650 tokens of unrelated text, `int8()` scored 0.000 truncated, 0.93 with `stride(64)` at the default `maxLength(512)`, and 0.99 with `maxLength(128).stride(32)`; the text without the sentence scored 0.000 in every setting. Shorter passages still score a little higher, but full 512-token passages work, and they need fewer model runs.

```java
try (var reranker = BgeSearchReranker.builder().stride(64).build()) {
    float score = reranker.score("How many people live in Berlin?", longDocument);
}
```

## Result types

### Embeddings

`encode()` returns a `float[]` — a dense vector representation of the input text. Use cosine similarity to compare embeddings:

```java
static double cosineSimilarity(float[] a, float[] b) {
    double dot = 0, normA = 0, normB = 0;
    for (int i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}
```

### Reranking scores

`score()` returns a `float` in the range [0, 1] — the sigmoid-normalized relevance score for a query-document pair. Higher means more relevant. Scores of different models are not comparable: a threshold tuned for one reranker does not carry over to the other.

`scoreBatch()` returns a `float[]` — one score per document, scored against the same query.

## Pooling strategies

The embedder supports three pooling strategies for converting token-level representations into a single sentence embedding:

| Strategy | Description |
|----------|-------------|
| `MEAN` | Average of all token embeddings (default, best for most tasks) |
| `CLS` | Uses only the `[CLS]` token embedding |
| `MAX` | Element-wise maximum across all token embeddings |

## Available embedding models

| Model | Dim | Pooling | Normalize | Text Prefix | MTEB Avg |
|-------|-----|---------|-----------|-------------|----------|
| `inference4j/all-MiniLM-L6-v2` | 384 | MEAN | Optional | — | 56.26 |
| `inference4j/all-mpnet-base-v2` | 768 | MEAN | Optional | — | 57.78 |
| `inference4j/bge-base-en-v1.5` | 768 | CLS | Recommended | — | 63.55 |
| `inference4j/gte-base` | 768 | CLS | Recommended | — | 61.36 |
| `inference4j/nomic-embed-text-v1.5` | 768 (Matryoshka: 512, 256, 128, 64) | MEAN | Recommended | `search_query: ` / `search_document: ` | 62.28 |

### BGE example

```java
try (var embedder = SentenceTransformerEmbedder.builder()
        .modelId("inference4j/bge-base-en-v1.5")
        .poolingStrategy(PoolingStrategy.CLS)
        .normalize()
        .build()) {
    float[] embedding = embedder.encode("What is machine learning?");
}
```

### Nomic example (long context, prefixes, smaller vectors)

nomic-embed-text-v1.5 reads up to 8,192 tokens, so raise `maxLength` for long documents. It needs a task prefix: `"search_query: "` for queries and `"search_document: "` for documents. Pass the prefix per call, so one embedder (and one model in memory) serves both sides.

```java
try (var embedder = SentenceTransformerEmbedder.builder()
        .modelId("inference4j/nomic-embed-text-v1.5")
        .maxLength(8192)
        .normalize()
        .build()) {
    float[] query = embedder.encode("What is the capital of France?", "search_query: ");
    List<float[]> documents = embedder.encodeBatch(chunks, "search_document: ");
}
```

A per-call prefix replaces the builder's `.textPrefix(String)` for that call; `null` means no prefix. With `.stride(int)`, the prefix is repeated in every window.

The model was trained with Matryoshka representation learning, so `.dimensions(int)` can shorten its vectors with little loss. Smaller vectors cut index size and search time. Use the same `dimensions` for queries and documents.

| Dimensions | MTEB Avg |
|------------|----------|
| 768 | 62.28 |
| 512 | 61.96 |
| 256 | 61.04 |
| 128 | 59.34 |
| 64 | 56.10 |

Scores are from the [model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5). The card applies a layer norm before truncating. inference4j truncates and re-normalizes without it; the two match to a cosine similarity of 0.9999 or better on our reference set.

### E5 example (with text prefix)

E5 models require a text prefix: `"query: "` for queries, `"passage: "` for documents.

```java
try (var embedder = SentenceTransformerEmbedder.builder()
        .modelId("inference4j/e5-base-v2")
        .normalize()
        .build()) {
    float[] query = embedder.encode("What is Java?", "query: ");
    float[] passage = embedder.encode("Java is a programming language.", "passage: ");
}
```

If an embedder only ever sees one kind of input, set the prefix once with `.textPrefix("query: ")` and call `encode(String)`.

## Tips

- **Two-stage pipeline**: Use embeddings for fast top-K retrieval (cheap cosine similarity), then rerank the top candidates with the cross-encoder (expensive but more accurate).
- **Multilingual search**: use `BgeSearchReranker`; `MiniLMSearchReranker` and the English embedding models on this page only work well on English text.
- **Batch encoding**: Use `encodeBatch()` when encoding multiple texts — more efficient than calling `encode()` in a loop.
- **L2 normalization**: Enable `.normalize()` when comparing embeddings with cosine similarity. BGE, GTE, and E5 models all recommend normalization.
- **Text prefix**: Some models (E5, Nomic) require a text prefix. Check the model card for the correct prefix. Use `encode(text, prefix)` when queries and documents need different prefixes.
- Embedding dimension depends on the model: all-MiniLM-L6-v2 produces 384-dimensional vectors, while BGE/GTE/mpnet/Nomic produce 768-dimensional vectors. Nomic can be shortened with `.dimensions(int)`.
