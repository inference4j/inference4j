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
package io.github.inference4j.genai.vision;

import io.github.inference4j.genai.ModelSources;
import io.github.inference4j.generation.GenerationResult;
import io.github.inference4j.generation.GenerativeModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Runs real image generation with every vision-language preset.
 *
 * <p>The models are downloaded from Hugging Face on first run (requires network: Phi-3.5 Vision ~3.3 GB,
 * Qwen3-VL-2B ~1.4 GB).
 */
class VisionLanguageModelModelTest {

    private static final Path TEST_IMAGE = Path.of("src/modelTest/resources/fixtures/cat.jpg");

    static Stream<Arguments> presets() {
        return Stream.of(
                Arguments.of("phi-3.5-vision", (Supplier<GenerativeModel>) ModelSources::phi3Vision),
                Arguments.of("qwen3-vl-2b", (Supplier<GenerativeModel>) ModelSources::qwen3Vl2B));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("presets")
    void generateProducesNonEmptyOutput(String name, Supplier<GenerativeModel> preset) {
        try (var vision = VisionLanguageModel.builder().model(preset.get()).intraOpThreads(4).build()) {

            GenerationResult result = vision.generate(new VisionInput(TEST_IMAGE, "Describe this image."));

            assertThat(result.text()).isNotBlank();
            assertThat(result.generatedTokens()).isGreaterThan(0);
            assertThat(result.duration()).isNotNull();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("presets")
    void answerMentionsTheCat(String name, Supplier<GenerativeModel> preset) {
        try (var vision = VisionLanguageModel.builder().model(preset.get()).intraOpThreads(4).build()) {

            GenerationResult result = vision.generate(
                    new VisionInput(TEST_IMAGE, "What animal is in this image? Answer in one word."));

            assertThat(result.text().toLowerCase()).contains("cat");
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("presets")
    void defaultDecodingIsGreedy(String name, Supplier<GenerativeModel> preset) {
        try (var vision = VisionLanguageModel.builder().model(preset.get()).intraOpThreads(4).build()) {
            VisionInput input = new VisionInput(TEST_IMAGE, "Describe this image.");

            String first = vision.generate(input).text();
            String second = vision.generate(input).text();

            assertThat(second).isEqualTo(first);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("presets")
    void generateWithStreamingCollectsAllTokens(String name, Supplier<GenerativeModel> preset) {
        try (var vision = VisionLanguageModel.builder().model(preset.get()).intraOpThreads(4).build()) {

            List<String> streamedTokens = new ArrayList<>();
            GenerationResult result = vision.generate(
                    new VisionInput(TEST_IMAGE, "Describe this image."), streamedTokens::add);

            assertThat(streamedTokens).isNotEmpty();
            assertThat(String.join("", streamedTokens).strip()).isEqualTo(result.text());
        }
    }

    @Test
    void qwenFitsAPhonePhotoInTheDefaultMaxLength(@TempDir Path dir) throws Exception {
        BufferedImage photo = new BufferedImage(4000, 3000, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = photo.createGraphics();
        graphics.drawImage(ImageIO.read(TEST_IMAGE.toFile()), 0, 0, 4000, 3000, null);
        graphics.dispose();
        Path image = dir.resolve("photo.jpg");
        ImageIO.write(photo, "jpg", image.toFile());

        try (var vision = VisionLanguageModel.builder().model(ModelSources.qwen3Vl2B()).intraOpThreads(4).build()) {

            GenerationResult result = vision.generate(
                    new VisionInput(image, "What animal is in this image? Answer in one word."));

            assertThat(result.promptTokens()).isLessThan(1_400);
            assertThat(result.text().toLowerCase()).contains("cat");
        }
    }
}
