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

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.Map;

import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.vision.DetrDetector;
import io.github.inference4j.vision.ImageClassifier;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PoseDetector;
import io.github.inference4j.vision.RtmoPoseDetector;
import io.github.inference4j.vision.TextDetector;
import io.github.inference4j.vision.Yolo26Detector;
import io.github.inference4j.vision.YoloV8Detector;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;

class Inference4jVisionFactoryTest {

    @BeforeAll
    static void seedModelCache() throws IOException {
        Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
        for (String modelId : List.of("inference4j/dfine-small-coco", "inference4j/yolov8n", "inference4j/yolo26n")) {
            Path dir = Files.createDirectories(cache.resolve(modelId));
            try (InputStream stub = Inference4jVisionFactoryTest.class.getResourceAsStream("/detector-stub.onnx")) {
                Files.copy(stub, dir.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
            }
        }
        Path pose = Files.createDirectories(cache.resolve("inference4j/rtmo-s-coco"));
        try (InputStream stub = Inference4jVisionFactoryTest.class.getResourceAsStream("/pose-stub.onnx")) {
            Files.copy(stub, pose.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
        for (String modelId : List.of("acme/custom-detr", "acme/custom-yolov8", "acme/custom-yolo26",
                "acme/custom-rtmo")) {
            Path dir = Files.createDirectories(cache.resolve(modelId));
            Files.writeString(dir.resolve("model.onnx"), "not an onnx model", StandardCharsets.UTF_8);
        }
    }

    @Test
    void noBeansWhenDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.containsBean(ImageClassifier.class)).isFalse();
            assertThat(ctx.containsBean(ObjectDetector.class)).isFalse();
            assertThat(ctx.containsBean(TextDetector.class)).isFalse();
            assertThat(ctx.containsBean(PoseDetector.class)).isFalse();
        }
    }

    @Test
    void objectDetectorIsLazyAndDefaultsToDetr() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(ObjectDetector.class)).isEmpty();
            assertThat(ctx.getBean(ObjectDetector.class)).isInstanceOf(DetrDetector.class);
        }
    }

    @Test
    void yolov8AndYolo26BuildExpectedDetectors() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.object-detector.architecture", "yolov8"))) {
            assertThat(ctx.getBean(ObjectDetector.class)).isInstanceOf(YoloV8Detector.class);
        }
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.object-detector.architecture", "yolo26"))) {
            assertThat(ctx.getBean(ObjectDetector.class)).isInstanceOf(Yolo26Detector.class);
        }
    }

    @Test
    void loadsConfiguredCustomModelIds() {
        assertLoadsConfiguredModel("detr", "acme/custom-detr", "DetrDetector$Builder");
        assertLoadsConfiguredModel("yolov8", "acme/custom-yolov8", "YoloV8Detector$Builder");
        assertLoadsConfiguredModel("yolo26", "acme/custom-yolo26", "Yolo26Detector$Builder");
    }

    private void assertLoadsConfiguredModel(String architecture, String modelId, String builder) {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true,
                "inference4j.vision.object-detector.architecture", architecture,
                "inference4j.vision.object-detector.model-id", modelId))) {
            assertThatThrownBy(() -> ctx.getBean(ObjectDetector.class))
                    .hasStackTraceContaining(ModelLoadException.class.getName() + ": Failed to load model from")
                    .hasStackTraceContaining("models--" + modelId.replace("/", "--"))
                    .hasStackTraceContaining(builder);
        }
    }

    @Test
    void poseDetectorAppliesConfiguredThreshold() {
        BufferedImage image = new BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB);
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.pose-detector.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(PoseDetector.class)).isEmpty();
            PoseDetector detector = ctx.getBean(PoseDetector.class);
            assertThat(detector).isInstanceOf(RtmoPoseDetector.class);
            assertThat(detector.detect(image)).hasSize(2);
        }
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.pose-detector.enabled", true,
                "inference4j.vision.pose-detector.confidence-threshold", 0.85f))) {
            assertThat(ctx.getBean(PoseDetector.class).detect(image)).hasSize(1);
        }
    }

    @Test
    void userBeanOverridesAutoConfiguredDetector() {
        ObjectDetector custom = mock(ObjectDetector.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of("inference4j.vision.object-detector.enabled", true))
                .singletons(custom)
                .start()) {
            assertThat(ctx.getBean(ObjectDetector.class)).isSameAs(custom);
        }
    }
}
