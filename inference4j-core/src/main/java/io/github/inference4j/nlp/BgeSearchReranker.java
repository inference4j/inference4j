/*
 * Copyright 2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.inference4j.nlp;

import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.processing.TokenWindows;
import io.github.inference4j.processing.TruncationGuard;
import io.github.inference4j.processing.TruncationPolicy;
import io.github.inference4j.tokenizer.EncodedInput;
import io.github.inference4j.tokenizer.SpecialTokens;
import io.github.inference4j.tokenizer.Tokenizer;
import io.github.inference4j.tokenizer.TokenizerJsonParser;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Multilingual cross-encoder search reranker based on
 * <a href="https://huggingface.co/BAAI/bge-reranker-v2-m3">BAAI/bge-reranker-v2-m3</a>, an XLM-RoBERTa model
 * (568M parameters) that scores query–document pairs in over 100 languages.
 *
 * <h2>Presets</h2>
 * <pre>{@code
 * try (var reranker = BgeSearchReranker.int8().build()) {     // ~570 MB, int8 weights (default)
 *     float score = reranker.score("What is Java?", "Java is a programming language.");
 *     float[] scores = reranker.scoreBatch("What is Java?", List.of(
 *         "Java is a programming language.",
 *         "Java ist eine Programmiersprache.",
 *         "The weather is nice today."));
 * }
 * BgeSearchReranker.fp16()                                     // ~1.1 GB, half-precision weights
 * }</pre>
 * <p>Both are Apache-2.0, like the original model.
 *
 * <h2>Scores</h2>
 * <p>The score is the sigmoid of the model's relevance logit, from 0 to 1, as {@code FlagEmbedding}'s
 * {@code compute_score(..., normalize=True)} returns it. Higher is more relevant; the ranking is the same as the
 * raw logits'.
 *
 * <h2>Input layout and truncation</h2>
 * <p>A pair is encoded as {@code <s> query </s></s> document </s>}, as the model's {@code tokenizer.json}
 * post-processor does. As in {@code FlagEmbedding}, the query is cut to three quarters of {@code maxLength} tokens
 * and the document fills the rest; {@link Builder#truncation(TruncationPolicy)} decides whether cutting either is
 * allowed. With {@link Builder#stride(int)} set, a long document is scored passage by passage instead and the best
 * passage score is returned (MaxP).
 *
 * <p>Instances are thread-safe and meant to be shared.
 *
 * @see SearchReranker
 */
public class BgeSearchReranker implements SearchReranker {

    private static final String INT8 = "inference4j/bge-reranker-v2-m3";
    private static final String FP16 = "inference4j/bge-reranker-v2-m3-fp16";
    private static final int DEFAULT_MAX_LENGTH = 512;
    private static final int DEFAULT_BATCH_SIZE = 1;

    private final InferenceSession session;
    private final Tokenizer tokenizer;
    private final SpecialTokens special;
    private final long padId;
    private final int maxLength;
    private final Integer stride;
    private final int batchSize;
    private final TruncationGuard truncationGuard;

    private BgeSearchReranker(Builder builder, InferenceSession session, Tokenizer tokenizer, SpecialTokens special,
                              long padId) {
        this.session = session;
        this.tokenizer = tokenizer;
        this.special = special;
        this.padId = padId;
        this.maxLength = builder.maxLength;
        this.stride = builder.stride;
        this.batchSize = builder.batchSize;
        this.truncationGuard = new TruncationGuard("BgeSearchReranker", builder.truncation);
    }

    /** bge-reranker-v2-m3 with int8 weights (~570 MB), the default. */
    public static Builder int8() {
        return new Builder().modelId(INT8);
    }

    /** bge-reranker-v2-m3 with fp16 weights (~1.1 GB): closest to the original scores, twice the size. */
    public static Builder fp16() {
        return new Builder().modelId(FP16);
    }

    /** A builder for the default model, {@link #int8()}. */
    public static Builder builder() {
        return int8();
    }

    @Override
    public Float run(QueryDocumentPair input) {
        return score(input.query(), input.document());
    }

    @Override
    public float score(String query, String document) {
        return scoreBatch(query, List.of(document))[0];
    }

    /**
     * Scores every document against the query, running the model on up to {@link Builder#batchSize(int)} sequences
     * at a time.
     */
    @Override
    public float[] scoreBatch(String query, List<String> documents) {
        if (documents.isEmpty()) {
            return new float[0];
        }
        long[] queryIds = queryTokens(query);
        List<long[]> sequences = new ArrayList<>();
        int[] firstSequence = new int[documents.size() + 1];
        for (int i = 0; i < documents.size(); i++) {
            firstSequence[i] = sequences.size();
            sequences.addAll(pairSequences(queryIds, tokenizer.encode(documents.get(i), Integer.MAX_VALUE).inputIds()));
        }
        firstSequence[documents.size()] = sequences.size();

        float[] sequenceScores = run(sequences);
        float[] scores = new float[documents.size()];
        for (int i = 0; i < documents.size(); i++) {
            float best = sequenceScores[firstSequence[i]];
            for (int s = firstSequence[i] + 1; s < firstSequence[i + 1]; s++) {
                best = Math.max(best, sequenceScores[s]);       // MaxP: the best passage scores the document
            }
            scores[i] = best;
        }
        return scores;
    }

    @Override
    public void close() {
        session.close();
    }

    /** The query's tokens, cut to three quarters of {@code maxLength} as in {@code FlagEmbedding}. */
    private long[] queryTokens(String query) {
        long[] ids = tokenizer.encode(query, Integer.MAX_VALUE).inputIds();
        int limit = maxLength * 3 / 4;
        if (ids.length <= limit) {
            return ids;
        }
        long[] kept = Arrays.copyOf(ids, limit);
        long[] mask = new long[limit];
        Arrays.fill(mask, 1L);
        truncationGuard.check(new EncodedInput(kept, mask, new long[limit], null, ids.length), limit,
                "kept the start of the query");
        return kept;
    }

    /** The sequences one document is scored on: one, or one per passage with {@code stride}. */
    private List<long[]> pairSequences(long[] queryIds, long[] documentIds) {
        int budget = Math.max(0, maxLength - special.pairCount() - queryIds.length);
        if (documentIds.length <= budget) {
            return List.of(special.wrap(queryIds, documentIds));
        }
        if (stride != null && budget > stride) {
            List<long[]> passages = new ArrayList<>();
            for (TokenWindows.Window passage : TokenWindows.plan(documentIds.length, budget, stride)) {
                passages.add(special.wrap(queryIds,
                        Arrays.copyOfRange(documentIds, passage.start(), passage.end())));
            }
            return passages;
        }
        // HuggingFace's only_second truncation: the document gives way, the query is kept
        long[] pair = special.wrap(queryIds, Arrays.copyOf(documentIds, budget));
        long[] mask = new long[pair.length];
        Arrays.fill(mask, 1L);
        int original = queryIds.length + documentIds.length + special.pairCount();
        truncationGuard.check(new EncodedInput(pair, mask, new long[pair.length], null, original), maxLength,
                "kept the start of the document");
        return List.of(pair);
    }

    /** One score per sequence, run in padded batches of similar length. */
    private float[] run(List<long[]> sequences) {
        Integer[] order = new Integer[sequences.size()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, Comparator.comparingInt(i -> -sequences.get(i).length));

        float[] scores = new float[sequences.size()];
        for (int from = 0; from < order.length; from += batchSize) {
            int count = Math.min(batchSize, order.length - from);
            int longest = sequences.get(order[from]).length;
            long[] inputIds = new long[count * longest];
            long[] attentionMask = new long[count * longest];
            Arrays.fill(inputIds, padId);
            for (int b = 0; b < count; b++) {
                long[] sequence = sequences.get(order[from + b]);
                System.arraycopy(sequence, 0, inputIds, b * longest, sequence.length);
                Arrays.fill(attentionMask, b * longest, b * longest + sequence.length, 1L);
            }
            long[] shape = {count, longest};
            Map<String, Tensor> inputs = new LinkedHashMap<>();
            inputs.put("input_ids", Tensor.fromLongs(inputIds, shape));
            inputs.put("attention_mask", Tensor.fromLongs(attentionMask, shape));
            Tensor output = session.run(inputs).values().iterator().next();
            float[] logits = output.toFloats();
            int columns = logits.length / count;
            for (int b = 0; b < count; b++) {
                scores[order[from + b]] = sigmoid(logits[b * columns]);
            }
        }
        return scores;
    }

    private static float sigmoid(float logit) {
        return (float) (1.0 / (1.0 + Math.exp(-logit)));
    }

    public static class Builder extends AbstractModelBuilder<BgeSearchReranker, Builder> {
        private int maxLength = DEFAULT_MAX_LENGTH;
        private TruncationPolicy truncation;
        private Integer stride;
        private int batchSize = DEFAULT_BATCH_SIZE;

        public Builder() {
            super(INT8);
        }

        /**
         * Maximum tokens per model run, query, document and special tokens included. Defaults to 512, the length
         * {@code FlagEmbedding} uses; the model accepts up to 8192, at a cost in speed and memory. At least 16.
         */
        public Builder maxLength(int maxLength) {
            if (maxLength < 16) {
                throw new IllegalArgumentException("maxLength must be at least 16, got " + maxLength);
            }
            this.maxLength = maxLength;
            return this;
        }

        /**
         * What to do with a query or document cut to fit {@code maxLength}. Defaults to
         * {@link TruncationPolicy#TRUNCATE}, which keeps the first tokens and logs a warning;
         * {@link TruncationPolicy#FAIL} throws instead.
         */
        public Builder truncation(TruncationPolicy truncation) {
            this.truncation = truncation;
            return this;
        }

        /**
         * Scores documents longer than {@code maxLength} in full with MaxP: the document is split into passages
         * that share {@code stride} tokens, each passage is scored with the query, and the highest score is
         * returned. {@code 0} gives consecutive passages. Off by default. When the query leaves no more than
         * {@code stride} tokens per passage, the document is truncated instead.
         */
        public Builder stride(int stride) {
            if (stride < 0) {
                throw new IllegalArgumentException("stride must not be negative, got " + stride);
            }
            this.stride = stride;
            return this;
        }

        /**
         * Most sequences (documents, or passages with {@link #stride(int)}) per model run in
         * {@link BgeSearchReranker#scoreBatch(String, List)}, padded to the longest of them. Defaults to 1: each
         * document is scored on its own, so its score does not depend on the other documents. With the
         * {@link BgeSearchReranker#int8() int8} weights, whose activations are quantized per run, a larger batch
         * shifts scores slightly (by up to about 0.04) with what else is in the batch; on CPU it is only
         * moderately faster.
         */
        public Builder batchSize(int batchSize) {
            if (batchSize < 1) {
                throw new IllegalArgumentException("batchSize must be positive, got " + batchSize);
            }
            this.batchSize = batchSize;
            return this;
        }

        @Override
        public BgeSearchReranker build() {
            return load(List.of("model.onnx", "tokenizer.json"), files -> {
                Path tokenizerPath = files.file("tokenizer.json");
                Tokenizer tokenizer = TokenizerJsonParser.parseUnigram(tokenizerPath).build();
                SpecialTokens special = TokenizerJsonParser.parseSpecialTokens(tokenizerPath);
                Integer pad = TokenizerJsonParser.parseAddedTokens(tokenizerPath).get("<pad>");
                return new BgeSearchReranker(this, files.session("model.onnx"), tokenizer, special,
                        pad != null ? pad : 1L);
            });
        }
    }
}
