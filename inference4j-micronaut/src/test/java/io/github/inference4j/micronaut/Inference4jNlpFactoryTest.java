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
package io.github.inference4j.micronaut;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import io.github.inference4j.InferenceTask;
import io.github.inference4j.exception.InputTooLongException;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.GliclassDecisionModel;
import io.github.inference4j.nlp.MiniLMSearchReranker;
import io.github.inference4j.nlp.YesNoQuestion;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;

class Inference4jNlpFactoryTest {

    private static final String MINIMAL_WORDPIECE_VOCAB = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n";

    @BeforeAll
    static void seedModelCache() throws IOException {
        Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
        deleteRecursively(cache.resolve("hub/models--inference4j--bge-reranker-v2-m3"));
        deleteRecursively(cache.resolve("hub/models--inference4j--gliclass-v4-edge"));
        Path decisionDir = Files.createDirectories(cache.resolve("inference4j/gliclass-v4-edge"));
        try (InputStream stub = Inference4jNlpFactoryTest.class.getResourceAsStream("/decision-stub.onnx")) {
            Files.copy(stub, decisionDir.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
        Files.writeString(decisionDir.resolve("tokenizer.json"), DECISION_TOKENIZER_JSON, StandardCharsets.UTF_8);
        for (String modelId : List.of("inference4j/ms-marco-MiniLM-L-6-v2", "inference4j/bge-reranker-v2-m3")) {
            Path dir = Files.createDirectories(cache.resolve(modelId));
            try (InputStream stub = Inference4jNlpFactoryTest.class.getResourceAsStream("/reranker-stub.onnx")) {
                Files.copy(stub, dir.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
            }
            if (modelId.contains("MiniLM")) {
                Files.writeString(dir.resolve("vocab.txt"), MINIMAL_WORDPIECE_VOCAB, StandardCharsets.UTF_8);
            } else {
                Files.writeString(dir.resolve("tokenizer.json"), BGE_TOKENIZER_JSON, StandardCharsets.UTF_8);
            }
        }
    }

    @Test
    void noBeansWhenDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.containsBean(TextClassifier.class)).isFalse();
            assertThat(ctx.containsBean(TextEmbedder.class)).isFalse();
            assertThat(ctx.containsBean(SearchReranker.class)).isFalse();
            assertThat(ctx.containsBean(NamedEntityRecognizer.class)).isFalse();
            assertThat(ctx.containsBean(PromptInjectionDetector.class)).isFalse();
            assertThat(ctx.containsBean(ZeroShotEntityRecognizer.class)).isFalse();
            assertThat(ctx.containsBean(DecisionModel.class)).isFalse();
        }
    }

    @Test
    void defaultSearchRerankerIsLazyMiniLM() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.search-reranker.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(SearchReranker.class)).isEmpty();
            assertThat(ctx.getBean(SearchReranker.class)).isInstanceOf(MiniLMSearchReranker.class);
        }
    }

    @Test
    void bgeSearchRerankerUsesItsOwnDefaultModel() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.search-reranker.enabled", true,
                "inference4j.nlp.search-reranker.model", "bge"))) {
            assertThat(ctx.getBean(SearchReranker.class)).isInstanceOf(BgeSearchReranker.class);
        }
    }

    @Test
    void textEmbedderRequiresModelIdWhenEnabled() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.text-embedder.enabled", true))) {
            assertThatThrownBy(() -> ctx.getBean(TextEmbedder.class))
                    .hasStackTraceContaining("inference4j.nlp.text-embedder.model-id");
        }
    }

    @Test
    void multiInterfaceDetectorsDoNotCollideWithClassifierOrNer() {
        TextClassifier customClassifier = mock(TextClassifier.class);
        NamedEntityRecognizer customNer = mock(NamedEntityRecognizer.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of(
                        "inference4j.nlp.text-classifier.enabled", true,
                        "inference4j.nlp.prompt-injection-detector.enabled", true,
                        "inference4j.nlp.named-entity-recognizer.enabled", true,
                        "inference4j.nlp.zero-shot-entity-recognizer.enabled", true))
                .singletons(customClassifier, customNer)
                .start()) {

            assertThat(ctx.getBeanDefinitions(TextClassifier.class)).hasSize(1);
            assertThat(ctx.getBeanDefinitions(NamedEntityRecognizer.class)).hasSize(1);
            assertThat(ctx.getBeanDefinitions(PromptInjectionDetector.class)).hasSize(1);
            assertThat(ctx.getBeanDefinitions(ZeroShotEntityRecognizer.class)).hasSize(1);
            assertThat(ctx.getBean(TextClassifier.class)).isSameAs(customClassifier);
            assertThat(ctx.getBean(NamedEntityRecognizer.class)).isSameAs(customNer);
        }
    }

    @Test
    void userBeanOverridesAutoConfiguredSearchReranker() {
        SearchReranker custom = mock(SearchReranker.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of("inference4j.nlp.search-reranker.enabled", true))
                .singletons(custom)
                .start()) {
            assertThat(ctx.getBean(SearchReranker.class)).isSameAs(custom);
        }
    }

    @Test
    void decisionModelIsLazyAndOverridesCleanly() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.decision-model.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(DecisionModel.class)).isEmpty();
            DecisionModel model = ctx.getBean(DecisionModel.class);
            assertThat(model).isInstanceOf(GliclassDecisionModel.class);
            assertThat(ctx.getBeansOfType(InferenceTask.class)).contains(model);
            assertThat(model.decide("a b", ChoiceQuestion.of("a", "b", "f")).choice()).isEqualTo("f");
            assertThat(model.decide("c", YesNoQuestion.of("b", "f", "a")).value()).isTrue();
        }
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.decision-model.enabled", true,
                "inference4j.nlp.decision-model.yes-no-threshold", 0.95f,
                "inference4j.nlp.decision-model.max-length", 10))) {
            DecisionModel model = ctx.getBean(DecisionModel.class);
            // softmax(1.3, 0.8) ~= 0.622 < 0.95
            assertThat(model.decide("c", YesNoQuestion.of("b", "f", "a")).value()).isFalse();
            assertThatThrownBy(() -> model.decide("a", ChoiceQuestion.of("a b c d e", "b", "f")))
                    .isInstanceOf(InputTooLongException.class);
        }
        DecisionModel custom = mock(DecisionModel.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of("inference4j.nlp.decision-model.enabled", true))
                .singletons(custom)
                .start()) {
            assertThat(ctx.getBean(DecisionModel.class)).isSameAs(custom);
        }
    }

    private static void deleteRecursively(Path dir) throws IOException {
        if (!Files.exists(dir)) {
            return;
        }
        try (Stream<Path> paths = Files.walk(dir)) {
            for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(path);
            }
        }
    }

    private static final String SPECIAL_TOKEN = """
            {"id": %d, "content": "%s", "single_word": false, "lstrip": false, "rstrip": false, \
            "normalized": false, "special": true}""";

    private static final String BGE_TOKENIZER_JSON = """
            {
              "version": "1.0",
              "added_tokens": [%s, %s, %s, %s],
              "normalizer": null,
              "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": "</s>", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}},
                         {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "special_tokens": {
                  "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
                  "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}
                }
              },
              "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
                ["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["\u2581hello", -1.0], ["\u2581world", -1.0]]}
            }
            """.formatted(SPECIAL_TOKEN.formatted(0, "<s>"), SPECIAL_TOKEN.formatted(1, "<pad>"),
            SPECIAL_TOKEN.formatted(2, "</s>"), SPECIAL_TOKEN.formatted(3, "<unk>"));

    private static final String DECISION_TOKENIZER_JSON = """
            {
              "version": "1.0",
              "added_tokens": [%s, %s, %s, %s, %s, %s, %s, %s],
              "normalizer": {"type": "NFC"},
              "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}},
                         {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
                "special_tokens": {
                  "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                  "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
                }
              },
              "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
                ["[PAD]", 0.0], ["[CLS]", 0.0], ["[SEP]", 0.0], ["[UNK]", 0.0], ["[MASK]", 0.0],
                ["<unused_5>", -100.0], ["<unused_6>", -100.0], ["<unused_7>", -100.0],
                ["\u2581a", -1.0], ["\u2581b", -1.0], ["\u2581c", -1.0], ["\u2581d", -1.0],
                ["\u2581e", -1.0], ["\u2581f", -1.0]]}
            }
            """.formatted(SPECIAL_TOKEN.formatted(0, "[PAD]"), SPECIAL_TOKEN.formatted(1, "[CLS]"),
            SPECIAL_TOKEN.formatted(2, "[SEP]"), SPECIAL_TOKEN.formatted(3, "[UNK]"),
            SPECIAL_TOKEN.formatted(4, "[MASK]"), SPECIAL_TOKEN.formatted(5, "<<LABEL>>"),
            SPECIAL_TOKEN.formatted(6, "<<SEP>>"), SPECIAL_TOKEN.formatted(7, "<<EXAMPLE>>"));
}
