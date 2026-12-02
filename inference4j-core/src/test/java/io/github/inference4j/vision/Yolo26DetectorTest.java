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

package io.github.inference4j.vision;

import io.github.inference4j.model.ModelSource;
import io.github.inference4j.TestModels;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.preprocessing.image.Labels;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

import static org.assertj.core.api.Assertions.*;

class Yolo26DetectorTest {

    // YOLO26 output: logits [1, numProposals, numClasses], boxes [1, numProposals, 4]
    private static final int NUM_CLASSES = 5;
    private static final int NUM_PROPOSALS = 300;

    private static final Labels TEST_LABELS = Labels.of(List.of(
            "person", "bicycle", "car", "motorcycle", "airplane"
    ));

    // Default image dimensions
    private static final int ORIG_W = 1280;
    private static final int ORIG_H = 720;
    private static final int INPUT = 640;

    /**
     * Creates synthetic logits array [1, numProposals, numClasses].
     * Each entry in proposals is {class0_logit, class1_logit, ...}.
     * Remaining proposals are filled with large negative values (low confidence after sigmoid).
     */
    private static float[] createLogits(float[]... proposals) {
        float[] logits = new float[NUM_PROPOSALS * NUM_CLASSES];
        // Fill with large negative values so sigmoid → ~0
        java.util.Arrays.fill(logits, -10f);
        for (int p = 0; p < proposals.length; p++) {
            for (int cls = 0; cls < NUM_CLASSES; cls++) {
                logits[p * NUM_CLASSES + cls] = proposals[p][cls];
            }
        }
        return logits;
    }

    /**
     * Creates synthetic boxes array [1, numProposals, 4].
     * Each entry is {cx, cy, w, h} in normalized 0-1 coords.
     * Remaining proposals are filled with zeros.
     */
    private static float[] createBoxes(float[]... proposals) {
        float[] boxes = new float[NUM_PROPOSALS * 4];
        for (int p = 0; p < proposals.length; p++) {
            System.arraycopy(proposals[p], 0, boxes, p * 4, 4);
        }
        return boxes;
    }

    private static long[] logitsShape() {
        return new long[]{1, NUM_PROPOSALS, NUM_CLASSES};
    }

    private static long[] boxesShape() {
        return new long[]{1, NUM_PROPOSALS, 4};
    }

    @Test
    void postProcess_filtersLowConfidenceDetections() {
        float[] logits = createLogits(
                // logit=2 → sigmoid~0.88 (high), logit=-2 → sigmoid~0.12 (low)
                new float[]{2.0f, -5f, -5f, -5f, -5f},   // person, high confidence
                new float[]{-2.0f, -3f, -5f, -5f, -5f}    // all low after sigmoid
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.2f, 0.2f},
                new float[]{0.2f, 0.2f, 0.1f, 0.1f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(1);
        assertThat(results.get(0).label()).isEqualTo("person");
    }

    @Test
    void postProcess_appliesSigmoidToLogits() {
        // logit=0 → sigmoid=0.5 exactly
        float[] logits = createLogits(
                new float[]{0f, -10f, -10f, -10f, -10f}
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.1f, 0.1f}
        );

        // With threshold just below 0.5, should pass
        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.49f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(1);
        assertThat(results.get(0).confidence()).isCloseTo(0.5f, within(1e-5f));

        // With threshold just above 0.5, should be filtered
        List<Detection> filtered = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.51f, INPUT, ORIG_W, ORIG_H);

        assertThat(filtered).isEmpty();
    }

    @Test
    void postProcess_correctCoordinateConversion() {
        // 1280x720 letterboxed into 640x640: scale 0.5, image 640x360, 140 px of padding above and below.
        // Normalized box cx=0.5, cy=0.5, w=0.25, h=0.5 → input pixels x 240..400, y 160..480
        // → original x=240/0.5=480 .. 800, y=(160-140)/0.5=40 .. (480-140)/0.5=680
        float[] logits = createLogits(
                new float[]{3.0f, -5f, -5f, -5f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.25f, 0.5f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(1);
        BoundingBox box = results.get(0).box();
        assertThat(box.x1()).isCloseTo(480f, within(1e-1f));
        assertThat(box.y1()).isCloseTo(40f, within(1e-1f));
        assertThat(box.x2()).isCloseTo(800f, within(1e-1f));
        assertThat(box.y2()).isCloseTo(680f, within(1e-1f));
    }

    @Test
    void oneQueryCanYieldSeveralClasses() {
        // One query confident about both person and bicycle: both pairs are kept, as Ultralytics does
        float[] logits = createLogits(
                new float[]{3.0f, 2.0f, -5f, -5f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.2f, 0.2f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).extracting(Detection::label).containsExactly("person", "bicycle");
    }

    @Test
    void postProcess_sortedByConfidenceDescending() {
        // Three proposals with different confidence levels
        // logit=1 → sigmoid~0.73, logit=3 → sigmoid~0.95, logit=2 → sigmoid~0.88
        float[] logits = createLogits(
                new float[]{1.0f, -5f, -5f, -5f, -5f},
                new float[]{3.0f, -5f, -5f, -5f, -5f},
                new float[]{2.0f, -5f, -5f, -5f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.2f, 0.2f, 0.1f, 0.1f},
                new float[]{0.5f, 0.5f, 0.1f, 0.1f},
                new float[]{0.8f, 0.8f, 0.1f, 0.1f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(3);
        assertThat(results.get(0).confidence()).isGreaterThan(results.get(1).confidence());
        assertThat(results.get(1).confidence()).isGreaterThan(results.get(2).confidence());
    }

    @Test
    void postProcess_emptyWhenAllBelowThreshold() {
        float[] logits = createLogits(
                new float[]{-3f, -4f, -5f, -5f, -5f},
                new float[]{-2f, -3f, -5f, -5f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.2f, 0.2f},
                new float[]{0.2f, 0.2f, 0.1f, 0.1f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).isEmpty();
    }

    @Test
    void postProcess_correctLabelAndClassIndex() {
        // Best class is "motorcycle" (index 3): logit=4 → sigmoid~0.98
        float[] logits = createLogits(
                new float[]{-5f, -5f, -5f, 4.0f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.5f, 0.5f, 0.2f, 0.2f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(1);
        assertThat(results.get(0).label()).isEqualTo("motorcycle");
        assertThat(results.get(0).classIndex()).isEqualTo(3);
    }

    @Test
    void postProcess_clipsCoordinatesToImageBounds() {
        // Box that extends beyond image boundaries
        // cx=0.05, w=0.2 → x1=-0.05 (clipped to 0), x2=0.15
        float[] logits = createLogits(
                new float[]{3.0f, -5f, -5f, -5f, -5f}
        );
        float[] boxes = createBoxes(
                new float[]{0.05f, 0.05f, 0.2f, 0.2f}
        );

        List<Detection> results = Yolo26Detector.postProcess(logits, logitsShape(),
                boxes, boxesShape(), TEST_LABELS, 0.5f, INPUT, ORIG_W, ORIG_H);

        assertThat(results).hasSize(1);
        BoundingBox box = results.get(0).box();
        assertThat(box.x1()).as("x1 should be >= 0, was " + box.x1()).isGreaterThanOrEqualTo(0);
        assertThat(box.y1()).as("y1 should be >= 0, was " + box.y1()).isGreaterThanOrEqualTo(0);
        assertThat(box.x2()).as("x2 should be <= " + ORIG_W + ", was " + box.x2()).isLessThanOrEqualTo(ORIG_W);
        assertThat(box.y2()).as("y2 should be <= " + ORIG_H + ", was " + box.y2()).isLessThanOrEqualTo(ORIG_H);
    }

    // --- Builder validation ---

    @Test
    void builder_invalidModelSource_throws() {
        ModelSource badSource = id -> Path.of("/nonexistent/path/" + id);
        assertThatThrownBy(() ->
                Yolo26Detector.builder()
                        .inputName("images")
                        .modelSource(badSource)
                        .build())
                .isInstanceOf(ModelSourceException.class);
    }

    // --- Inference flow ---

    @Test
    void detectFindsThePersonTheModelReports(@TempDir Path dir) {
        // One query: class 0 logit 3 (sigmoid 0.953), a centered box a quarter of the image wide and high
        try (Yolo26Detector model = Yolo26Detector.builder()
                .modelId("acme/tiny")
                .modelSource(TestModels.model(dir, "yolo26-one-person"))
                .confidenceThreshold(0.5f)
                .build()) {
            List<Detection> results = model.detect(new BufferedImage(100, 100, BufferedImage.TYPE_INT_RGB));

            assertThat(results).singleElement().satisfies(detection -> {
                assertThat(detection.label()).isEqualTo("person");
                assertThat(detection.confidence()).isCloseTo(0.9526f, within(1e-4f));
                assertThat(detection.box().x1()).isCloseTo(37.5f, within(1e-3f));
                assertThat(detection.box().y1()).isCloseTo(37.5f, within(1e-3f));
                assertThat(detection.box().x2()).isCloseTo(62.5f, within(1e-3f));
                assertThat(detection.box().y2()).isCloseTo(62.5f, within(1e-3f));
            });
        }
    }

    @Test
    void closedDetectorRejectsDetect(@TempDir Path dir) {
        Yolo26Detector model = Yolo26Detector.builder()
                .modelId("acme/tiny")
                .modelSource(TestModels.model(dir, "yolo26-one-person"))
                .build();

        model.close();

        assertThatThrownBy(() -> model.detect(new BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB)))
                .isInstanceOf(IllegalStateException.class);
    }

    // --- License warning ---

    @Test
    void buildWarnsOnceAboutAgplForDefaultWeights() {
        List<String> warnings = WarningLog.of(Yolo26Detector.class, () -> buildIgnoringMissingModel(null));

        assertThat(warnings).singleElement().asString()
                .contains("inference4j/yolo26n", "AGPL-3.0", "DetrDetector");
    }

    @Test
    void buildDoesNotWarnForCustomModelId() {
        List<String> warnings = WarningLog.of(Yolo26Detector.class, () -> buildIgnoringMissingModel("my-org/my-detector"));

        assertThat(warnings).isEmpty();
    }

    private static void buildIgnoringMissingModel(String modelId) {
        ModelSource missing = id -> Path.of("/nonexistent/path/" + id);
        Yolo26Detector.Builder builder = Yolo26Detector.builder()
                .inputName("images")
                .modelSource(missing);
        if (modelId != null) {
            builder.modelId(modelId);
        }
        assertThatThrownBy(builder::build).isInstanceOf(ModelSourceException.class);
    }
}
