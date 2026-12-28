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
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Map;

import io.github.inference4j.genai.audio.WhisperSpeechModel;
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
}
