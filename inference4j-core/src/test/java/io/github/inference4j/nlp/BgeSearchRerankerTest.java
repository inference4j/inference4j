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

import io.github.inference4j.TestModels;
import io.github.inference4j.exception.InputTooLongException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.processing.TruncationPolicy;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Supplier;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * Runs {@link BgeSearchReranker} on the {@code tokens-position-sum} fixture, whose logit is
 * {@code 0.001 * sum(id * (position + 1))} over the unmasked tokens, with a tiny XLM-RoBERTa-style tokenizer:
 * {@code <s>} 0, {@code <pad>} 1, {@code </s>} 2, {@code <unk>} 3 and the words {@code a} to {@code f} as 4 to 9.
 * A score therefore pins down the exact token layout of the sequence the model was given.
 */
class BgeSearchRerankerTest {

    private static final long CLS = 0;
    private static final long SEP = 2;

    @TempDir
    Path dir;

    private ModelSource source;

    @BeforeEach
    void setUp() throws IOException {
        source = TestModels.model(dir, "tokens-position-sum");
        writeTokenizer(dir);
    }

    @Test
    void pairIsEncodedLikeXlmRoberta() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            // <s> a b </s></s> c </s>
            assertThat(reranker.score("a b", "c")).isCloseTo(expected(CLS, 4, 5, SEP, SEP, 6, SEP), within(1e-6f));
        }
    }

    @Test
    void runScoresTheSameAsScore() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            assertThat(reranker.run(new QueryDocumentPair("a b", "c d")))
                    .isEqualTo(reranker.score("a b", "c d"));
        }
    }

    @Test
    void scoreIsTheSigmoidOfTheLogit() {
        // <s> f </s></s> f f f </s>: 0.001 * (0 + 18 + 6 + 8 + 45 + 54 + 63 + 16) = 0.21
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            assertThat(reranker.score("f", "f f f")).isCloseTo((float) (1 / (1 + Math.exp(-0.21))), within(1e-6f));
        }
    }

    @Test
    void emptyQueryAndDocumentKeepTheSpecialTokens() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            assertThat(reranker.score("", "a")).isCloseTo(expected(CLS, SEP, SEP, 4, SEP), within(1e-6f));
            assertThat(reranker.score("a", "")).isCloseTo(expected(CLS, 4, SEP, SEP, SEP), within(1e-6f));
        }
    }

    @Test
    void unknownCharactersBecomeTheUnknownToken() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            assertThat(reranker.score("a", "xyz")).isCloseTo(expected(CLS, 4, SEP, SEP, 3, SEP), within(1e-6f));
        }
    }

    @Test
    void scoreBatchPadsDocumentsOfDifferentLengthsAndKeepsTheirOrder() {
        List<String> documents = List.of("c", "a b c d e f", "d e", "f");
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().batchSize(4))) {
            float[] scores = reranker.scoreBatch("a", documents);

            assertThat(scores).containsExactly(new float[]{
                    expected(CLS, 4, SEP, SEP, 6, SEP),
                    expected(CLS, 4, SEP, SEP, 4, 5, 6, 7, 8, 9, SEP),
                    expected(CLS, 4, SEP, SEP, 7, 8, SEP),
                    expected(CLS, 4, SEP, SEP, 9, SEP)}, within(1e-6f));
        }
    }

    @Test
    void batchSizeDoesNotChangeTheScores() {
        List<String> documents = List.of("c", "a b c d e f", "d e", "f", "b b");
        float[] together;
        float[] oneByOne;
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().batchSize(8))) {
            together = reranker.scoreBatch("a b", documents);
        }
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            oneByOne = reranker.scoreBatch("a b", documents);
        }
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().batchSize(2))) {
            assertThat(reranker.scoreBatch("a b", documents)).containsExactly(together, within(1e-6f));
        }
        assertThat(oneByOne).containsExactly(together, within(1e-6f));
    }

    @Test
    void scoreBatchOfNoDocumentsIsEmpty() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder())) {
            assertThat(reranker.scoreBatch("a", List.of())).isEmpty();
        }
    }

    @Test
    void longDocumentIsTruncatedToFitMaxLength() {
        // maxLength 16 with a one-token query leaves 16 - 4 - 1 = 11 document tokens
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().maxLength(16))) {
            assertThat(reranker.score("a", "a b c d e f a b c d e f a"))
                    .isCloseTo(expected(CLS, 4, SEP, SEP, 4, 5, 6, 7, 8, 9, 4, 5, 6, 7, 8, SEP), within(1e-6f));
        }
    }

    @Test
    void longQueryIsCutToThreeQuartersOfMaxLength() {
        // 12 of the 13 query tokens are kept, which leaves the document no room
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().maxLength(16))) {
            assertThat(reranker.score("f e d c b a f e d c b a f", "a"))
                    .isCloseTo(expected(CLS, 9, 8, 7, 6, 5, 4, 9, 8, 7, 6, 5, 4, SEP, SEP, SEP), within(1e-6f));
        }
    }

    @Test
    void failPolicyRejectsALongDocument() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder()
                .maxLength(16).truncation(TruncationPolicy.FAIL))) {
            assertThat(reranker.score("a", "a b c d e f a b c d e")).isPositive();    // 11 tokens fit
            assertThatThrownBy(() -> reranker.score("a", "a b c d e f a b c d e f"))
                    .isInstanceOf(InputTooLongException.class);
        }
    }

    @Test
    void failPolicyRejectsALongQuery() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder()
                .maxLength(16).truncation(TruncationPolicy.FAIL))) {
            assertThatThrownBy(() -> reranker.score("a b c d e f a b c d e f a", ""))
                    .isInstanceOf(InputTooLongException.class);
        }
    }

    @Test
    void strideScoresEveryPassageAndKeepsTheBest() {
        // 11 tokens per passage sharing 3: passages [0, 11) and [4, 15) of the 15 document tokens
        long[] document = {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 9, 9, 9, 9};
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder()
                .maxLength(16).stride(3).truncation(TruncationPolicy.FAIL))) {
            float score = reranker.score("a", "a a a a a a a a a a a f f f f");

            float first = expected(pair(new long[]{4}, Arrays.copyOfRange(document, 0, 11)));
            float second = expected(pair(new long[]{4}, Arrays.copyOfRange(document, 4, 15)));
            assertThat(second).isGreaterThan(first);
            assertThat(score).isCloseTo(second, within(1e-6f));
        }
    }

    @Test
    void strideKeepsTheBestPassageForEveryDocumentOfABatch() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder()
                .maxLength(16).stride(3).batchSize(8))) {
            float[] scores = reranker.scoreBatch("a", List.of(
                    "f f f f a a a a a a a a a a a", "b", "a a a a a a a a a a a f f f f"));

            assertThat(scores[1]).isCloseTo(expected(CLS, 4, SEP, SEP, 5, SEP), within(1e-6f));
            assertThat(scores[0]).isCloseTo(expected(pair(new long[]{4},
                    new long[]{9, 9, 9, 9, 4, 4, 4, 4, 4, 4, 4})), within(1e-6f));
            assertThat(scores[2]).isCloseTo(expected(pair(new long[]{4},
                    new long[]{4, 4, 4, 4, 4, 4, 4, 9, 9, 9, 9})), within(1e-6f));
        }
    }

    @Test
    void strideLeavesADocumentThatFitsInOnePass() {
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().maxLength(16).stride(3))) {
            assertThat(reranker.score("a", "b c")).isCloseTo(expected(CLS, 4, SEP, SEP, 5, 6, SEP), within(1e-6f));
        }
    }

    @Test
    void strideNoSmallerThanThePassageFallsBackToTruncation() {
        // A 9-token query leaves 16 - 4 - 9 = 3 tokens per passage, not more than the stride
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder()
                .maxLength(16).stride(3).truncation(TruncationPolicy.FAIL))) {
            assertThatThrownBy(() -> reranker.score("a b c d e f a b c", "a b c d"))
                    .isInstanceOf(InputTooLongException.class);
        }
    }

    @Test
    void presetsResolveTheirModels() {
        assertThat(resolvedModelId(BgeSearchReranker::int8)).isEqualTo("inference4j/bge-reranker-v2-m3");
        assertThat(resolvedModelId(BgeSearchReranker::fp16)).isEqualTo("inference4j/bge-reranker-v2-m3-fp16");
        assertThat(resolvedModelId(BgeSearchReranker::builder)).isEqualTo("inference4j/bge-reranker-v2-m3");
    }

    @Test
    void builderRejectsInvalidOptions() {
        assertThatThrownBy(() -> BgeSearchReranker.builder().maxLength(15))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> BgeSearchReranker.builder().stride(-1))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> BgeSearchReranker.builder().batchSize(0))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void missingTokenizerFails() throws IOException {
        Files.delete(dir.resolve("tokenizer.json"));

        assertThatThrownBy(() -> reranker(BgeSearchReranker.builder()))
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("tokenizer.json");
    }

    @Test
    void sharedRerankerScoresConcurrently() throws Exception {
        List<String> documents = List.of("c", "a b c d e f", "d e", "f", "b b", "e");
        try (BgeSearchReranker reranker = reranker(BgeSearchReranker.builder().batchSize(2))) {
            float[] sequential = reranker.scoreBatch("a b", documents);
            ExecutorService pool = Executors.newFixedThreadPool(4);
            try {
                List<Callable<float[]>> calls = new ArrayList<>();
                for (int i = 0; i < 16; i++) {
                    calls.add(() -> reranker.scoreBatch("a b", documents));
                }
                for (Future<float[]> result : pool.invokeAll(calls)) {
                    assertThat(result.get()).containsExactly(sequential, within(1e-6f));
                }
            } finally {
                pool.shutdown();
            }
        }
    }

    @Test
    void closedRerankerRejectsScore() {
        BgeSearchReranker reranker = reranker(BgeSearchReranker.builder());

        reranker.close();

        assertThatThrownBy(() -> reranker.score("a", "b")).isInstanceOf(IllegalStateException.class);
    }

    private BgeSearchReranker reranker(BgeSearchReranker.Builder builder) {
        return builder.modelSource(source).build();
    }

    private String resolvedModelId(Supplier<BgeSearchReranker.Builder> preset) {
        List<String> ids = new CopyOnWriteArrayList<>();
        try (BgeSearchReranker ignored = preset.get().modelSource(id -> {
            ids.add(id);
            return dir;
        }).build()) {
            return ids.get(0);
        }
    }

    private static long[] pair(long[] query, long[] document) {
        long[] ids = new long[query.length + document.length + 4];
        ids[0] = CLS;
        System.arraycopy(query, 0, ids, 1, query.length);
        ids[query.length + 1] = SEP;
        ids[query.length + 2] = SEP;
        System.arraycopy(document, 0, ids, query.length + 3, document.length);
        ids[ids.length - 1] = SEP;
        return ids;
    }

    /** The fixture's score for a sequence: sigmoid(0.001 * sum of id * (position + 1)). */
    private static float expected(long... ids) {
        double sum = 0;
        for (int i = 0; i < ids.length; i++) {
            sum += ids[i] * (i + 1);
        }
        return (float) (1 / (1 + Math.exp(-0.001 * sum)));
    }

    /** An XLM-RoBERTa-style Unigram tokenizer.json with the words a to f, laid out like bge-reranker-v2-m3's. */
    private static void writeTokenizer(Path dir) throws IOException {
        String special = """
                {"id": %d, "content": "%s", "single_word": false, "lstrip": false, "rstrip": false,
                 "normalized": false, "special": true}""";
        StringBuilder vocab = new StringBuilder("[\"<s>\", 0.0], [\"<pad>\", 0.0], [\"</s>\", 0.0], [\"<unk>\", 0.0]");
        for (char word = 'a'; word <= 'f'; word++) {
            vocab.append(", [\"▁").append(word).append("\", -1.0]");
        }
        String json = """
                {
                  "version": "1.0",
                  "added_tokens": [%s, %s, %s, %s],
                  "normalizer": null,
                  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always",
                                    "split": true},
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                               {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                    "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                             {"SpecialToken": {"id": "</s>", "type_id": 0}},
                             {"SpecialToken": {"id": "</s>", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}},
                             {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                    "special_tokens": {
                      "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
                      "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}
                    }
                  },
                  "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [%s]}
                }
                """.formatted(special.formatted(0, "<s>"), special.formatted(1, "<pad>"),
                special.formatted(2, "</s>"), special.formatted(3, "<unk>"), vocab);
        Files.writeString(dir.resolve("tokenizer.json"), json);
    }
}
