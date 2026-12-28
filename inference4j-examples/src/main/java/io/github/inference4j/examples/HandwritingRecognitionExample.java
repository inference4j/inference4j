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

package io.github.inference4j.examples;

import java.nio.file.Path;

import io.github.inference4j.vision.OcrPipeline;
import io.github.inference4j.vision.TextLine;
import io.github.inference4j.vision.TrOcrRecognizer;

/**
 * Demonstrates handwriting recognition with TrOCR.
 *
 * Reads a handwritten note line by line: the default PP-OCRv6 detector finds the lines and a TrOCR
 * recognizer, fine-tuned on handwriting, reads each of them.
 *
 * Run with: ./gradlew :inference4j-examples:run -PmainClass=io.github.inference4j.examples.HandwritingRecognitionExample
 */
public class HandwritingRecognitionExample {

    public static void main(String[] args) throws Exception {
        Path imagePath = Path.of(
                HandwritingRecognitionExample.class.getResource("/fixtures/handwritten_note.png").toURI());

        System.out.println("=== Handwriting Recognition (TrOCR) ===");
        try (OcrPipeline ocr = OcrPipeline.builder()
                .recognizer(TrOcrRecognizer.smallHandwritten().build())
                .build()) {
            for (TextLine line : ocr.read(imagePath)) {
                // TrOCR writes punctuation as its training data does, as separate words: "... at ten ."
                String text = line.text().replaceAll(" ([.,;:!?])", "$1");
                System.out.printf("%-45s confidence %.2f  at %s%n", text, line.confidence(), line.region().box());
            }
        }
    }
}
