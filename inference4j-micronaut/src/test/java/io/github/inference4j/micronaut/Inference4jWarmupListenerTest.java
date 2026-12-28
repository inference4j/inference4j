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
import java.util.Map;

import io.github.inference4j.genai.audio.WhisperSpeechModel;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PoseDetector;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class Inference4jWarmupListenerTest {

    @BeforeAll
    static void seedModelCache() throws IOException {
        Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
        Path det = Files.createDirectories(cache.resolve("inference4j/dfine-small-coco"));
        try (InputStream stub = Inference4jWarmupListenerTest.class.getResourceAsStream("/detector-stub.onnx")) {
            Files.copy(stub, det.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
        Path pose = Files.createDirectories(cache.resolve("inference4j/rtmo-s-coco"));
        try (InputStream stub = Inference4jWarmupListenerTest.class.getResourceAsStream("/pose-stub.onnx")) {
            Files.copy(stub, pose.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
        Path decision = Files.createDirectories(cache.resolve("inference4j/gliclass-v4-edge"));
        try (InputStream stub = Inference4jWarmupListenerTest.class.getResourceAsStream("/decision-stub.onnx")) {
            Files.copy(stub, decision.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
        Files.writeString(decision.resolve("tokenizer.json"), DECISION_TOKENIZER_JSON, StandardCharsets.UTF_8);
    }

    @Test
    void leavesBeansLazyWhenWarmupIsDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.pose-detector.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(ObjectDetector.class)).isEmpty();
            assertThat(ctx.getActiveBeanRegistrations(PoseDetector.class)).isEmpty();
        }
    }

    @Test
    void warmsOnlyTasksWithEffectiveWarmupTrue() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.warmup", true,
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.pose-detector.enabled", true,
                "inference4j.vision.pose-detector.warmup", false))) {
            assertThat(ctx.getActiveBeanRegistrations(ObjectDetector.class)).hasSize(1);
            assertThat(ctx.getActiveBeanRegistrations(PoseDetector.class)).isEmpty();
        }

        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.object-detector.warmup", true,
                "inference4j.vision.pose-detector.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(ObjectDetector.class)).hasSize(1);
            assertThat(ctx.getActiveBeanRegistrations(PoseDetector.class)).isEmpty();
        }
    }

    @Test
    void doesNotWarmWhisperViaSpeechRecognizerWhenWhisperWarmupIsDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.warmup", true,
                "inference4j.audio.speech-recognizer.enabled", true,
                "inference4j.genai.whisper.enabled", true,
                "inference4j.genai.whisper.warmup", false))) {
            assertThat(ctx.getActiveBeanRegistrations(WhisperSpeechModel.class)).isEmpty();
        }

        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.audio.speech-recognizer.enabled", true,
                "inference4j.audio.speech-recognizer.warmup", true,
                "inference4j.genai.whisper.enabled", true,
                "inference4j.genai.whisper.warmup", false))) {
            assertThat(ctx.getActiveBeanRegistrations(WhisperSpeechModel.class)).isEmpty();
        }
    }

    @Test
    void warmsDecisionModelOnlyWhenRequested() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.decision-model.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(DecisionModel.class)).isEmpty();
        }

        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.nlp.decision-model.enabled", true,
                "inference4j.nlp.decision-model.warmup", true))) {
            assertThat(ctx.getActiveBeanRegistrations(DecisionModel.class)).hasSize(1);
        }
    }

    private static final String SPECIAL_TOKEN = """
            {"id": %d, "content": "%s", "single_word": false, "lstrip": false, "rstrip": false, \
            "normalized": false, "special": true}""";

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
                ["\u2581a", -1.0], ["\u2581b", -1.0], ["\u2581f", -1.0]]}
            }
            """.formatted(SPECIAL_TOKEN.formatted(0, "[PAD]"), SPECIAL_TOKEN.formatted(1, "[CLS]"),
            SPECIAL_TOKEN.formatted(2, "[SEP]"), SPECIAL_TOKEN.formatted(3, "[UNK]"),
            SPECIAL_TOKEN.formatted(4, "[MASK]"), SPECIAL_TOKEN.formatted(5, "<<LABEL>>"),
            SPECIAL_TOKEN.formatted(6, "<<SEP>>"), SPECIAL_TOKEN.formatted(7, "<<EXAMPLE>>"));
}
