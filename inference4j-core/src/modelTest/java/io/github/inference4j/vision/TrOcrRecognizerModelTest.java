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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Reads lines rendered in open handwriting and typewriter fonts (IAM and SROIE images cannot be redistributed) and
 * compares with what Hugging Face transformers reads from the same images with the original PyTorch checkpoints,
 * recorded in {@code trocr-lines.json} by onnx-exporter's {@code validation/trocr_fixtures.py}.
 *
 * <p>Parity on real handwriting was measured when the presets were added, on 500 lines of the IAM test set: see
 * the OCR page of the documentation.
 */
class TrOcrRecognizerModelTest {

    private static final JsonNode LINES = lines();

    @Test
    void smallHandwrittenReadsHandwritingAsTransformersDoes() {
        try (TextRecognizer recognizer = TrOcrRecognizer.smallHandwritten().build()) {
            assertReadsAsTransformers(recognizer, "trocr-small-handwritten", "trocr-handwritten-blue.png");
            assertReadsAsTransformers(recognizer, "trocr-small-handwritten", "trocr-handwritten-pencil.png");
        }
    }

    @Test
    void baseHandwrittenReadsHandwritingAsTransformersDoes() {
        try (TextRecognizer recognizer = TrOcrRecognizer.baseHandwritten().build()) {
            assertReadsAsTransformers(recognizer, "trocr-base-handwritten", "trocr-handwritten-blue.png");
            assertReadsAsTransformers(recognizer, "trocr-base-handwritten", "trocr-handwritten-pencil.png");
        }
    }

    @Test
    void smallPrintedReadsAReceiptLineAsTransformersDoes() {
        try (TextRecognizer recognizer = TrOcrRecognizer.smallPrinted().build()) {
            assertReadsAsTransformers(recognizer, "trocr-small-printed", "trocr-printed-receipt.png");
        }
    }

    @Test
    void basePrintedReadsAReceiptLineAsTransformersDoes() {
        try (TextRecognizer recognizer = TrOcrRecognizer.basePrinted().build()) {
            assertReadsAsTransformers(recognizer, "trocr-base-printed", "trocr-printed-receipt.png");
        }
    }

    @Test
    void smallCheckpointMisreadsColoredInkUnlessTheLineIsTurnedGray() {
        // "She left the keys on the kitchen table ." in gray; transformers reads the line in color as a run of
        // single letters (text_in_color in the fixture), and so does the recognizer with the conversion off
        try (TextRecognizer inColor = TrOcrRecognizer.smallHandwritten().grayscale(false).build()) {
            String read = inColor.recognize(image("trocr-handwritten-blue.png")).text();

            assertThat(read).doesNotContain("keys", "kitchen", "table");
        }
    }

    @Test
    void readsAHandwrittenNoteLineByLineThroughTheOcrPipeline() {
        // The note is written in blue ink on cream paper; IAM transcribes punctuation as a separate word
        try (OcrPipeline ocr = OcrPipeline.builder()
                .recognizer(TrOcrRecognizer.smallHandwritten().build())
                .build()) {
            List<TextLine> lines = ocr.read(image("trocr-handwritten-note.png"));

            assertThat(lines).extracting(TextLine::text).containsExactly(
                    "The meeting was moved to Thursday at ten .",
                    "Please bring the signed forms with you .",
                    "We walked along the river until sunset .",
                    "Call me when you arrive at the station .");
            assertThat(lines).allSatisfy(line -> assertThat(line.confidence()).isGreaterThan(0.9f));
        }
    }

    /** The text must be the reference's; the confidence may differ in the last digits from one CPU to another. */
    private static void assertReadsAsTransformers(TextRecognizer recognizer, String checkpoint, String file) {
        JsonNode expected = LINES.get(file).get("checkpoints").get(checkpoint);

        RecognizedText read = recognizer.recognize(image(file));

        assertThat(read.text()).as(file).isEqualTo(expected.get("text").asText());
        assertThat(read.confidence()).as(file)
                .isCloseTo((float) expected.get("confidence").asDouble(), within(0.005f));
    }

    private static BufferedImage image(String file) {
        try (InputStream in = TrOcrRecognizerModelTest.class.getResourceAsStream("/fixtures/" + file)) {
            return ImageIO.read(in);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static JsonNode lines() {
        try (InputStream in = TrOcrRecognizerModelTest.class.getResourceAsStream("/fixtures/trocr-lines.json")) {
            return new ObjectMapper().readTree(in).get("lines");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
