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

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import io.github.inference4j.Tensor;
import io.github.inference4j.TestModels;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.model.ModelSource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.assertj.core.api.Assertions.*;

class DepthAnythingEstimatorTest {

    // --- Resize Tests ---

    @Test
    void resizeForModel_roundsBothDimensionsToPatchMultiple() {
        BufferedImage image = new BufferedImage(300, 200, BufferedImage.TYPE_INT_RGB);
        BufferedImage resized = DepthAnythingEstimator.resizeForModel(image, 518);

        assertThat(resized.getWidth() % 14).as("Width must be a multiple of 14").isZero();
        assertThat(resized.getHeight() % 14).as("Height must be a multiple of 14").isZero();
    }

    @Test
    void resizeForModel_preservesAspectRatioApproximately() {
        BufferedImage image = new BufferedImage(400, 200, BufferedImage.TYPE_INT_RGB);
        BufferedImage resized = DepthAnythingEstimator.resizeForModel(image, 518);

        float originalRatio = 400f / 200f;
        float resizedRatio = (float) resized.getWidth() / resized.getHeight();
        // Rounding to a multiple of 14 perturbs the ratio slightly
        assertThat(resizedRatio).isCloseTo(originalRatio, within(0.15f));
    }

    @Test
    void resizeForModel_scalesLongerEdgeToTarget() {
        BufferedImage image = new BufferedImage(1000, 500, BufferedImage.TYPE_INT_RGB);
        BufferedImage resized = DepthAnythingEstimator.resizeForModel(image, 518);

        assertThat(resized.getWidth()).isBetween(504, 532);
    }

    @Test
    void roundToMultipleOf_roundsUpAndEnforcesMinimum() {
        assertThat(DepthAnythingEstimator.roundToMultipleOf(1, 14)).isEqualTo(14);
        assertThat(DepthAnythingEstimator.roundToMultipleOf(14, 14)).isEqualTo(14);
        assertThat(DepthAnythingEstimator.roundToMultipleOf(15, 14)).isEqualTo(28);
        assertThat(DepthAnythingEstimator.roundToMultipleOf(0, 14)).isEqualTo(14);
    }

    // --- Preprocessing Tests ---

    @Test
    void imageToTensor_appliesImageNetNormalizationInNchw() {
        BufferedImage image = new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
        image.setRGB(0, 0, 0xFF8000);

        Tensor tensor = DepthAnythingEstimator.imageToTensor(image);
        float[] data = tensor.toFloats();

        assertThat(tensor.shape()).isEqualTo(new long[]{1, 3, 1, 1});
        assertThat(data[0]).isCloseTo((1f - 0.485f) / 0.229f, within(1e-4f));
        assertThat(data[1]).isCloseTo((128f / 255f - 0.456f) / 0.224f, within(1e-4f));
        assertThat(data[2]).isCloseTo((0f - 0.406f) / 0.225f, within(1e-4f));
    }

    // --- Depth Plane Tests ---

    @Test
    void squeezeTo2D_handlesRank3Output() {
        Tensor depth = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{1, 2, 2});
        assertThat(DepthAnythingEstimator.squeezeTo2D(depth).toFloats2D()[1]).isEqualTo(new float[]{3f, 4f});
    }

    @Test
    void squeezeTo2D_handlesRank4Output() {
        // Some exports emit [1, 1, H, W] instead of [1, H, W]
        Tensor depth = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{1, 1, 2, 2});
        assertThat(DepthAnythingEstimator.squeezeTo2D(depth).toFloats2D()[1]).isEqualTo(new float[]{3f, 4f});
    }

    @Test
    void squeezeTo2D_throwsWhenNotReducibleTo2D() {
        Tensor depth = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f},
                new long[]{2, 2, 2});
        assertThatThrownBy(() -> DepthAnythingEstimator.squeezeTo2D(depth))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("2D");
    }

    @Test
    void findDepthOutput_prefersNamedOutput() {
        Map<String, Tensor> outputs = new LinkedHashMap<>();
        outputs.put("other", Tensor.fromFloats(new float[]{9f}, new long[]{1, 1, 1}));
        outputs.put("predicted_depth", Tensor.fromFloats(new float[]{1f}, new long[]{1, 1, 1}));

        assertThat(DepthAnythingEstimator.findDepthOutput(outputs).toFloats()).containsExactly(1f);
    }

    @Test
    void findDepthOutput_fallsBackToFirstOutput() {
        Map<String, Tensor> outputs = new LinkedHashMap<>();
        outputs.put("depth", Tensor.fromFloats(new float[]{7f}, new long[]{1, 1, 1}));

        assertThat(DepthAnythingEstimator.findDepthOutput(outputs).toFloats()).containsExactly(7f);
    }

    // --- Resampling Tests ---

    @Test
    void resample_copiesRowsWhenDimensionsAlreadyMatch() {
        Tensor src = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{2, 2});
        float[][] result = DepthAnythingEstimator.resample(src.asFloatBuffer(), 2, 2, 2, 2);
        assertThat(result[0]).isEqualTo(new float[]{1f, 2f});
        assertThat(result[1]).isEqualTo(new float[]{3f, 4f});
    }

    @Test
    void resample_preservesCornerValues() {
        Tensor src = Tensor.fromFloats(new float[]{0f, 10f, 20f, 30f}, new long[]{2, 2});
        float[][] result = DepthAnythingEstimator.resample(src.asFloatBuffer(), 2, 2, 4, 4);

        assertThat(result[0][0]).isCloseTo(0f, within(1e-4f));
        assertThat(result[0][3]).isCloseTo(10f, within(1e-4f));
        assertThat(result[3][0]).isCloseTo(20f, within(1e-4f));
        assertThat(result[3][3]).isCloseTo(30f, within(1e-4f));
    }

    @Test
    void resample_interpolatesBetweenCorners() {
        Tensor src = Tensor.fromFloats(new float[]{0f, 10f, 0f, 10f}, new long[]{2, 2});
        float[][] result = DepthAnythingEstimator.resample(src.asFloatBuffer(), 2, 2, 3, 3);
        assertThat(result[0][1]).isCloseTo(5f, within(1e-4f));
    }

    @Test
    void resample_producesRequestedDimensionsAndHandlesSizeOne() {
        Tensor src = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{2, 2});
        float[][] result = DepthAnythingEstimator.resample(src.asFloatBuffer(), 2, 2, 7, 5);
        assertThat(result.length).isEqualTo(5);
        assertThat(result[0].length).isEqualTo(7);

        Tensor single = Tensor.fromFloats(new float[]{42f}, new long[]{1, 1});
        float[][] broadcast = DepthAnythingEstimator.resample(single.asFloatBuffer(), 1, 1, 3, 2);
        assertThat(broadcast[0]).containsExactly(42f, 42f, 42f);
        assertThat(broadcast[1]).containsExactly(42f, 42f, 42f);
    }

    // --- End-to-End Tests ---
    // The fixture model returns the sum of the three normalized channels at each pixel as its depth.

    @TempDir
    Path dir;

    @Test
    void estimate_returnsDepthMapInOriginalImageDimensions() {
        try (DepthAnythingEstimator estimator = estimator()) {
            BufferedImage image = new BufferedImage(64, 32, BufferedImage.TYPE_INT_RGB);
            DepthMap depth = estimator.estimate(image);

            assertThat(depth.width()).isEqualTo(64);
            assertThat(depth.height()).isEqualTo(32);
            assertThat(depth.values().length).isEqualTo(32);
            assertThat(depth.values()[0].length).isEqualTo(64);
        }
    }

    @Test
    void estimate_exposesValueRange() {
        // Left half black, right half white: ImageNet-normalized channel sums of -5.958 and +7.318
        BufferedImage image = new BufferedImage(28, 28, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 28; y++) {
            for (int x = 14; x < 28; x++) {
                image.setRGB(x, y, 0xFFFFFF);
            }
        }

        try (DepthAnythingEstimator estimator = estimator()) {
            DepthMap depth = estimator.estimate(image);

            assertThat(depth.min()).isCloseTo(-5.958f, within(1e-2f));
            assertThat(depth.max()).isCloseTo(7.318f, within(1e-2f));
        }
    }

    @Test
    void estimate_producesRenderableImage() {
        try (DepthAnythingEstimator estimator = estimator()) {
            DepthMap depth = estimator.estimate(new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB));
            BufferedImage rendered = depth.toImage(Colormap.TURBO);

            assertThat(rendered.getWidth()).isEqualTo(16);
            assertThat(rendered.getHeight()).isEqualTo(16);
        }
    }

    @Test
    void closedEstimatorRejectsEstimate() {
        DepthAnythingEstimator estimator = estimator();

        estimator.close();

        assertThatThrownBy(() -> estimator.estimate(new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB)))
                .isInstanceOf(IllegalStateException.class);
    }

    /** No input name is set, so the builder takes the model's first input. */
    private DepthAnythingEstimator estimator() {
        return DepthAnythingEstimator.builder()
                .modelSource(TestModels.model(dir, "depth-channel-sum"))
                .targetSize(28)
                .build();
    }

    // --- Builder Tests ---

    @Test
    void builder_invalidModelSource_throws() {
        ModelSource badSource = id -> Path.of("/nonexistent/path/" + id);
        assertThatThrownBy(() ->
                DepthAnythingEstimator.builder()
                        .inputName("pixel_values")
                        .modelSource(badSource)
                        .build())
                .isInstanceOf(ModelSourceException.class);
    }
}
