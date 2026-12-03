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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ResolvedModel;
import io.github.inference4j.tokenizer.SpecialTokens;
import io.github.inference4j.tokenizer.Tokenizer;
import io.github.inference4j.tokenizer.TokenizerJsonParser;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Checks bge-reranker-v2-m3 (int8 and fp16) against onnx-exporter's
 * {@code validation/bge_reranker_v2_m3_validate.py}: 31 query-passage pairs in five languages, with the token ids
 * of the Hugging Face tokenizer, the logits of ONNX Runtime 1.28 in Python (batch 1) and of the original fp32 model
 * in PyTorch.
 */
class BgeSearchRerankerModelTest {

    private static final int MAX_LENGTH = 512;
    private static final String QUERY = "How many people live in Berlin?";
    // ~650 tokens of unrelated text, then the answer
    private static final String LONG_DOCUMENT_ANSWER_AT_END =
            "The orchestra rehearsed the symphony for weeks before the season opened in the autumn. ".repeat(40)
                    + "Berlin has a population of about 3.7 million people, making it the largest city in Germany.";
    private static final String LONG_DOCUMENT_IRRELEVANT =
            "The orchestra rehearsed the symphony for weeks before the season opened in the autumn. ".repeat(41);

    private static JsonNode pairs() {
        try (InputStream in = BgeSearchRerankerModelTest.class
                .getResourceAsStream("/fixtures/bge-reranker-v2-m3-parity.json")) {
            return new ObjectMapper().readTree(in).get("pairs");
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    @Nested
    class Int8 extends PresetTest {
        Int8() {
            // int8 quantizes activations per run: within 0.5 logit of PyTorch, measured 0.41. The ONNX reference was
            // recorded on arm64; x86 int8 kernels differ by up to 0.18 logit (Linux CI)
            super(BgeSearchReranker::int8, "inference4j/bge-reranker-v2-m3", "logit_onnx_int8", 0.5f, 0.5f, 0.03f);
        }
    }

    @Nested
    class Fp16 extends PresetTest {
        Fp16() {
            // measured 0.0054 against PyTorch; about 0.001 between arm64 and x86 ONNX Runtime
            super(BgeSearchReranker::fp16, "inference4j/bge-reranker-v2-m3-fp16", "logit_onnx_fp16", 0.01f, 0.01f,
                    1e-3f);
        }
    }

    @TestInstance(TestInstance.Lifecycle.PER_CLASS)
    abstract static class PresetTest {

        private final Supplier<BgeSearchReranker.Builder> builder;
        private final String modelId;
        private final String onnxLogitField;
        private final float torchLogitTolerance;
        /** Against ONNX Runtime 1.28 in Python, same graph and inputs, recorded on another CPU. */
        private final float onnxLogitTolerance;
        private final float onnxScoreTolerance;
        private final JsonNode pairs = pairs();

        private BgeSearchReranker reranker;
        private ResolvedModel model;

        PresetTest(Supplier<BgeSearchReranker.Builder> builder, String modelId, String onnxLogitField,
                   float torchLogitTolerance, float onnxLogitTolerance, float onnxScoreTolerance) {
            this.builder = builder;
            this.modelId = modelId;
            this.onnxLogitField = onnxLogitField;
            this.torchLogitTolerance = torchLogitTolerance;
            this.onnxLogitTolerance = onnxLogitTolerance;
            this.onnxScoreTolerance = onnxScoreTolerance;
        }

        @BeforeAll
        void setUp() {
            reranker = builder.get().sessionOptions(options -> options.setIntraOpNumThreads(4)).build();
            model = HuggingFaceModelSource.defaultInstance().open(modelId, List.of("model.onnx", "tokenizer.json"));
        }

        @AfterAll
        void tearDown() throws Exception {
            if (reranker != null) reranker.close();
            if (model != null) model.close();
        }

        @Test
        void tokenIdsMatchTheHuggingFaceTokenizer() {
            Path tokenizerJson = model.directory().resolve("tokenizer.json");
            Tokenizer tokenizer = TokenizerJsonParser.parseUnigram(tokenizerJson).build();
            SpecialTokens special = TokenizerJsonParser.parseSpecialTokens(tokenizerJson);
            for (JsonNode pair : pairs) {
                long[] query = tokenizer.encode(pair.get("query").asText(), Integer.MAX_VALUE).inputIds();
                query = Arrays.copyOf(query, Math.min(query.length, MAX_LENGTH * 3 / 4));
                long[] document = tokenizer.encode(pair.get("passage").asText(), Integer.MAX_VALUE).inputIds();
                int budget = MAX_LENGTH - special.pairCount() - query.length;
                long[] ids = special.wrap(query, Arrays.copyOf(document, Math.min(document.length, budget)));

                assertThat(ids).as(pair.get("id").asText()).containsExactly(longs(pair.get("input_ids")));
                assertThat(query.length + document.length + special.pairCount())
                        .as(pair.get("id").asText()).isEqualTo(pair.get("tokens_untruncated").asInt());
            }
        }

        @Test
        void rawLogitsMatchOnnxRuntimeInPython() {
            try (var session = InferenceSession.create(model, "model.onnx",
                    options -> options.setIntraOpNumThreads(4))) {
                for (JsonNode pair : pairs) {
                    long[] ids = longs(pair.get("input_ids"));
                    long[] mask = new long[ids.length];
                    Arrays.fill(mask, 1L);
                    Map<String, Tensor> inputs = new LinkedHashMap<>();
                    inputs.put("input_ids", Tensor.fromLongs(ids, new long[]{1, ids.length}));
                    inputs.put("attention_mask", Tensor.fromLongs(mask, new long[]{1, ids.length}));
                    float logit = session.run(inputs).get("logits").toFloats()[0];

                    assertThat(logit).as(pair.get("id").asText())
                            .isCloseTo((float) pair.get(onnxLogitField).asDouble(), within(onnxLogitTolerance));
                }
            }
        }

        @Test
        void scoresAreTheSigmoidOfTheOnnxLogits() {
            for (JsonNode pair : pairs) {
                float score = reranker.score(pair.get("query").asText(), pair.get("passage").asText());
                assertThat(score).as(pair.get("id").asText())
                        .isCloseTo(sigmoid(pair.get(onnxLogitField).asDouble()), within(onnxScoreTolerance));
            }
        }

        @Test
        void scoresStayCloseToPyTorch() {
            for (JsonNode pair : pairs) {
                float score = reranker.score(pair.get("query").asText(), pair.get("passage").asText());
                double logit = Math.log(score / (1.0 - score));
                assertThat(logit).as(pair.get("id").asText())
                        .isCloseTo(pair.get("logit_torch_fp32").asDouble(), within((double) torchLogitTolerance));
            }
        }

        @Test
        void rankingMatchesPyTorchForEveryQuery() {
            Map<String, List<JsonNode>> groups = new LinkedHashMap<>();
            for (JsonNode pair : pairs) {
                groups.computeIfAbsent(pair.get("query_id").asText(), k -> new ArrayList<>()).add(pair);
            }
            for (List<JsonNode> group : groups.values()) {
                String query = group.get(0).get("query").asText();
                float[] scores = reranker.scoreBatch(query,
                        group.stream().map(p -> p.get("passage").asText()).toList());
                for (int a = 0; a < group.size(); a++) {
                    for (int b = 0; b < group.size(); b++) {
                        if (group.get(a).get("logit_torch_fp32").asDouble()
                                > group.get(b).get("logit_torch_fp32").asDouble()) {
                            assertThat(scores[a]).as("%s above %s", group.get(a).get("id").asText(),
                                    group.get(b).get("id").asText()).isGreaterThan(scores[b]);
                        }
                    }
                }
            }
        }

        @Test
        void strideScoresARelevantPassageBeyondTheTokenLimit() {
            try (var maxP = builder.get().stride(64).build()) {
                float truncatedScore = reranker.score(QUERY, LONG_DOCUMENT_ANSWER_AT_END);
                float maxPScore = maxP.score(QUERY, LONG_DOCUMENT_ANSWER_AT_END);
                float[] ranked = maxP.scoreBatch(QUERY, List.of(LONG_DOCUMENT_IRRELEVANT, LONG_DOCUMENT_ANSWER_AT_END));

                assertThat(truncatedScore).as("truncated: the answer is cut off").isLessThan(0.1f);
                assertThat(maxPScore).as("MaxP: the answer passage is scored").isGreaterThan(0.5f);
                assertThat(ranked[1]).isGreaterThan(ranked[0]);
            }
        }

        private static float sigmoid(double logit) {
            return (float) (1.0 / (1.0 + Math.exp(-logit)));
        }

        private static long[] longs(JsonNode array) {
            long[] values = new long[array.size()];
            for (int i = 0; i < values.length; i++) {
                values[i] = array.get(i).asLong();
            }
            return values;
        }
    }
}
