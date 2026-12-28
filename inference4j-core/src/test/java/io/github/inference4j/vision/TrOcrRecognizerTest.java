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

import io.github.inference4j.TestModels;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.tokenizer.UnigramTokenizer;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * Runs the recognizer on the {@code trocr-*} fixtures, see {@code generate.py}: from the start token 2, each token
 * is the previous one plus a stride, modulo 8, until the end token 2 comes up. The stride is the image's mean after
 * normalization, rounded, plus 2: 1 for a black line, 2 for a mid-gray one and 3 for a white one. Token {@code t}
 * of a line (from 1) is chosen with logit {@code t} against seven zeros.
 *
 * <p>With the vocabulary written by {@link #setUp()}, ids 0, 1 and 3 are special tokens and 4 to 7 read
 * {@code a}, {@code  b}, {@code c} and {@code  d}.
 */
class TrOcrRecognizerTest {

    private static final int BLACK = 0x000000;
    private static final int GRAY = 0x808080;
    private static final int WHITE = 0xFFFFFF;

    @TempDir
    Path dir;

    @BeforeEach
    void setUp() {
        TestModels.install(dir, "trocr-encoder", "encoder_model.onnx");
        TestModels.install(dir, "trocr-decoder", "decoder_model.onnx");
        TestModels.install(dir, "trocr-decoder-with-past", "decoder_with_past_model.onnx");
        write("config.json", """
                {"decoder": {"max_position_embeddings": 512}}""");
        write("generation_config.json", """
                {"decoder_start_token_id": 2, "eos_token_id": 2}""");
        write("preprocessor_config.json", """
                {"size": {"height": 8, "width": 8}, "resample": 2,
                 "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}""");
        write("vocab.json", """
                {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "\u0120b": 5, "c": 6, "\u0120d": 7}""");
        write("merges.txt", "#version: 0.2\n");
    }

    @Test
    void readsTheTokensUpToTheEndTokenAndLeavesSpecialTokensOut() {
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            // stride 1: 3, 4, 5, 6, 7, 0, 1, then the end token; 3, 0 and 1 are <unk>, <s> and <pad>
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("a bc d");
        }
    }

    @Test
    void theImageDecidesTheText() {
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            // The strides 1, 2 and 3 show that pixels reach the encoder as pixel / 255, less 0.5, over 0.5
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("a bc d");   // -1
            assertThat(recognizer.recognize(line(GRAY)).text()).isEqualTo("ac");        // 0.004: 4, 6, 0
            assertThat(recognizer.recognize(line(WHITE)).text()).isEqualTo(" bca d");   // 1: 5, 0, 3, 6, 1, 4, 7
        }
    }

    @Test
    void confidenceIsTheMeanProbabilityOfTheTokensRead() {
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(line(BLACK)).confidence()).isCloseTo(meanProbability(7), within(1e-6f));
            assertThat(recognizer.recognize(line(GRAY)).confidence()).isCloseTo(meanProbability(3), within(1e-6f));
        }
    }

    @Test
    void colorIsReadAsGrayUnlessTurnedOff() {
        // Pure blue has luma 29, nearly black: stride 1. Kept in color, its three channels average -0.33: stride 2
        try (TextRecognizer gray = build(TrOcrRecognizer.baseHandwritten());
             TextRecognizer color = build(TrOcrRecognizer.baseHandwritten().grayscale(false))) {
            assertThat(gray.recognize(line(0x0000FF)).text()).isEqualTo("a bc d");
            assertThat(color.recognize(line(0x0000FF)).text()).isEqualTo("ac");
            assertThat(color.recognize(line(BLACK)).text()).isEqualTo("a bc d");
        }
    }

    @Test
    void lineWithNoTokensIsEmptyWithZeroConfidence() {
        // With this mean and deviation a black line normalizes to -2: stride 0, so the end token comes first
        write("preprocessor_config.json", """
                {"size": 8, "resample": 3, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.25, 0.25, 0.25]}""");
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(line(BLACK))).isEqualTo(new RecognizedText("", 0f));
        }
    }

    @Test
    void imagesOfAnySizeAndTypeAreResizedToTheModelInput() {
        BufferedImage wide = new BufferedImage(300, 40, BufferedImage.TYPE_INT_ARGB);
        fill(wide, 0xFF000000 | WHITE);
        // Half black, half white: resized to the 8 x 8 input its mean is 0, as a mid-gray line's
        BufferedImage halves = new BufferedImage(301, 9, BufferedImage.TYPE_3BYTE_BGR);
        for (int y = 0; y < 9; y++) {
            for (int x = 151; x < 301; x++) {
                halves.setRGB(x, y, WHITE);
            }
        }
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(wide)).isEqualTo(recognizer.recognize(line(WHITE)));
            assertThat(recognizer.recognize(halves).text()).isEqualTo("ac");
        }
    }

    @Test
    void maxNewTokensEndsTheLineEarly() {
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten().maxNewTokens(3))) {
            RecognizedText read = recognizer.recognize(line(BLACK));

            assertThat(read.text()).isEqualTo("a b");   // 3, 4, 5
            assertThat(read.confidence()).isCloseTo(meanProbability(3), within(1e-6f));
        }
    }

    @Test
    void maxNewTokensIsLoweredToTheDecoderPositionsWithAWarning() {
        write("config.json", """
                {"decoder": {"max_position_embeddings": 2}}""");
        List<TextRecognizer> built = new ArrayList<>();

        List<String> warnings = WarningLog.of(TrOcrRecognizer.class,
                () -> built.add(build(TrOcrRecognizer.baseHandwritten())));

        try (TextRecognizer recognizer = built.get(0)) {
            assertThat(warnings).singleElement().asString().contains("64", "2 positions");
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("a");   // 3, 4
        }
    }

    @Test
    void maxNewTokensMustBePositive() {
        assertThatThrownBy(() -> TrOcrRecognizer.builder().maxNewTokens(0))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void smallCheckpointsDecodeWithTheirSentencePieceTokenizer() {
        write("tokenizer.json", """
                {"model": {"type": "Unigram", "unk_id": 3, "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0],
                  ["<unk>", 0.0], ["\u2581a", -1.0], ["b", -1.0], ["\u2581c", -1.0], ["d", -1.0]]},
                 "added_tokens": [{"id": 0, "content": "<s>", "special": true},
                  {"id": 1, "content": "<pad>", "special": true}, {"id": 2, "content": "</s>", "special": true},
                  {"id": 3, "content": "<unk>", "special": true}]}""");
        try (TextRecognizer recognizer = build(TrOcrRecognizer.smallHandwritten())) {
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("ab cd");
        }
    }

    @Test
    void tokenizerProviderSelectsTheTokenizerOfACustomCheckpoint() {
        write("tokenizer.json", """
                {"model": {"type": "Unigram", "unk_id": 0, "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0],
                  ["x", -1.0], ["y", -1.0], ["z", -1.0], ["v", -1.0], ["w", -1.0]]}, "added_tokens": []}""");
        try (TextRecognizer recognizer = build(TrOcrRecognizer.builder()
                .modelId("my-org/my-trocr")
                .tokenizerProvider(UnigramTokenizer.provider()))) {
            assertThat(recognizer.recognize(line(GRAY)).text()).isEqualTo("yv");   // 4, 6, then <s>
        }
    }

    @Test
    void startAndEndTokensComeFromTheGenerationConfig() {
        // Starting from 3 with stride 1, the line is 4, 5, 6, then the end token 7
        write("generation_config.json", """
                {"decoder_start_token_id": 3, "eos_token_id": 7}""");
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("a bc");
        }
    }

    @Test
    void generationConfigWithoutAStartTokenFails() {
        write("generation_config.json", """
                {"eos_token_id": 2}""");

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("decoder_start_token_id");
    }

    @Test
    void configWithoutDecoderPositionsKeepsMaxNewTokens() {
        write("config.json", "{}");
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(line(BLACK)).text()).isEqualTo("a bc d");
        }
    }

    @Test
    void resamplingFiltersOtherThanBilinearAndBicubicFail() {
        write("preprocessor_config.json", """
                {"size": 8, "resample": 0, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}""");

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("resample 0");
    }

    @Test
    void preprocessorConfigWithoutASizeFails() {
        write("preprocessor_config.json", """
                {"resample": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}""");

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("size");
    }

    @Test
    void missingTokenizerFileFails() throws IOException {
        Files.delete(dir.resolve("merges.txt"));

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("merges.txt");
    }

    @Test
    void severalLinesAreReadInOrder() {
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            assertThat(recognizer.recognize(List.of(line(GRAY), line(BLACK), line(GRAY))))
                    .extracting(RecognizedText::text)
                    .containsExactly("ac", "a bc d", "ac");
        }
    }

    @Test
    void threadsSharingARecognizerEachReadTheirOwnLine() throws Exception {
        int[] colors = {BLACK, GRAY, WHITE};
        String[] texts = {"a bc d", "ac", " bca d"};
        ExecutorService threads = Executors.newFixedThreadPool(6);
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten())) {
            List<Future<String>> read = new ArrayList<>();
            for (int i = 0; i < 60; i++) {
                BufferedImage line = line(colors[i % 3]);
                read.add(threads.submit(() -> recognizer.recognize(line).text()));
            }
            for (int i = 0; i < read.size(); i++) {
                assertThat(read.get(i).get()).isEqualTo(texts[i % 3]);
            }
        } finally {
            threads.shutdownNow();
        }
    }

    @Test
    void lineWithOnlySpecialTokensIsEmptyWithZeroConfidence() {
        // stride 1 emits token 3 (<unk>, a special token) first; stopping after 1 token yields empty text
        try (TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten().maxNewTokens(1))) {
            assertThat(recognizer.recognize(line(BLACK))).isEqualTo(new RecognizedText("", 0f));
        }
    }

    @Test
    void preprocessorConfigWithNonNumericMeanFails() {
        write("preprocessor_config.json", """
                {"size": 8, "resample": 2, "image_mean": ["bad", 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}""");

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("numeric");
    }

    @Test
    void preprocessorConfigWithZeroStdFails() {
        write("preprocessor_config.json", """
                {"size": 8, "resample": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.0, 0.5]}""");

        assertThatThrownBy(() -> build(TrOcrRecognizer.baseHandwritten()))
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("zero");
    }

    @Test
    void closedRecognizerRejectsRecognize() {
        TextRecognizer recognizer = build(TrOcrRecognizer.baseHandwritten());

        recognizer.close();

        // Fail fast before preprocessing the image
        assertThatThrownBy(() -> recognizer.recognize((BufferedImage) null)).isInstanceOf(IllegalStateException.class);
    }

    @Test
    void presetsLoadTheirModelIds() {
        assertThat(requestedId(TrOcrRecognizer.builder())).isEqualTo("inference4j/trocr-small-handwritten");
        assertThat(requestedId(TrOcrRecognizer.smallHandwritten())).isEqualTo("inference4j/trocr-small-handwritten");
        assertThat(requestedId(TrOcrRecognizer.baseHandwritten())).isEqualTo("inference4j/trocr-base-handwritten");
        assertThat(requestedId(TrOcrRecognizer.smallPrinted())).isEqualTo("inference4j/trocr-small-printed");
        assertThat(requestedId(TrOcrRecognizer.basePrinted())).isEqualTo("inference4j/trocr-base-printed");
    }

    private TrOcrRecognizer build(TrOcrRecognizer.Builder builder) {
        return builder.modelSource(TestModels.source(dir)).build();
    }

    /** The mean probability of a line's first {@code count} tokens: token t has logit t against seven zeros. */
    private static float meanProbability(int count) {
        double sum = 0;
        for (int t = 1; t <= count; t++) {
            sum += Math.exp(t) / (Math.exp(t) + 7);
        }
        return (float) (sum / count);
    }

    private static String requestedId(TrOcrRecognizer.Builder builder) {
        String[] requested = new String[1];
        ModelSource missing = id -> {
            requested[0] = id;
            return Path.of("/nonexistent/path/" + id);
        };
        assertThatThrownBy(() -> builder.modelSource(missing).build()).isInstanceOf(ModelSourceException.class);
        return requested[0];
    }

    private static BufferedImage line(int rgb) {
        BufferedImage image = new BufferedImage(40, 8, BufferedImage.TYPE_INT_RGB);
        fill(image, rgb);
        return image;
    }

    private static void fill(BufferedImage image, int argb) {
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                image.setRGB(x, y, argb);
            }
        }
    }

    private void write(String name, String content) {
        try {
            Files.writeString(dir.resolve(name), content);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
