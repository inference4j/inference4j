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

import dev.langchain4j.data.document.DocumentParser;
import io.github.inference4j.langchain4j.Inference4jOcrDocumentParser;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.vision.OcrPipeline;
import io.github.inference4j.vision.PaddleTextDetector;
import io.github.inference4j.vision.PaddleTextRecognizer;
import io.github.inference4j.vision.TextDetector;
import io.github.inference4j.vision.TextRecognizer;
import io.micronaut.context.BeanContext;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Named;
import jakarta.inject.Singleton;

/**
 * Isolated factory for {@link Inference4jOcrDocumentParser} so {@code java.awt.*} and {@code OcrPipeline} classes
 * are never referenced when OCR document parsing is disabled.
 */
@Factory
@Requires(classes = { Inference4jOcrDocumentParser.class, DocumentParser.class })
public class Inference4jLangChain4jOcrFactory {

    @Singleton
    @Named("inference4j-ocr")
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.langchain4j.ocr-document-parser.enabled", value = "true")
    @Requires(missingBeans = Inference4jOcrDocumentParser.class)
    public Inference4jOcrDocumentParser ocrDocumentParser(
            BeanContext beanContext,
            Inference4jProperties properties,
            ModelSource modelSource) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        TextDetector detector = PaddleTextDetector.small().modelSource(modelSource).build();
        TextRecognizer recognizer;
        try {
            recognizer = PaddleTextRecognizer.small().modelSource(modelSource).build();
        } catch (RuntimeException ex) {
            detector.close();
            throw ex;
        }
        OcrPipeline.Builder pipelineBuilder = OcrPipeline.builder()
                .detector(detector)
                .recognizer(recognizer);
        Float minConfidence = properties.getLangchain4j().getOcrDocumentParser().getMinConfidence();
        if (minConfidence != null) {
            pipelineBuilder.minConfidence(minConfidence);
        }
        return new Inference4jOcrDocumentParser(pipelineBuilder.build());
    }
}
