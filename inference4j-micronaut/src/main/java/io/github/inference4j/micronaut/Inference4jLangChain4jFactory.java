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

import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

import dev.langchain4j.data.segment.TextSegmentTransformer;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.request.EmbeddingInputType;
import dev.langchain4j.model.scoring.ScoringModel;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.langchain4j.Inference4jAudioDocumentParser;
import io.github.inference4j.langchain4j.Inference4jEmbeddingModel;
import io.github.inference4j.langchain4j.Inference4jPiiRedactor;
import io.github.inference4j.langchain4j.Inference4jPromptInjectionGuardrail;
import io.github.inference4j.langchain4j.Inference4jScoringModel;
import io.github.inference4j.micronaut.Inference4jProperties.EmbeddingModelProperties;
import io.github.inference4j.micronaut.Inference4jProperties.PiiRedactorProperties;
import io.github.inference4j.micronaut.Inference4jProperties.PiiSource;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.nlp.NamedEntity;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.SentenceTransformerEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.micronaut.context.BeanContext;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Named;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for optional {@code inference4j-langchain4j} adapters.
 *
 * <p>Adapters that wrap an injected task bean do not declare {@code preDestroy = "close"} because the underlying
 * task bean owns its native session lifecycle.
 */
@Factory
@Requires(classes = { Inference4jEmbeddingModel.class, EmbeddingModel.class })
public class Inference4jLangChain4jFactory {

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.langchain4j.embedding-model.enabled", value = "true")
    @Requires(missingBeans = EmbeddingModel.class)
    public Inference4jEmbeddingModel embeddingModel(
            BeanContext beanContext,
            Inference4jProperties properties,
            ModelSource modelSource) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        EmbeddingModelProperties cfg = properties.getLangchain4j().getEmbeddingModel();
        String modelId = nonBlankOrNull(cfg.getModelId());
        if (modelId == null) {
            modelId = nonBlankOrNull(properties.getNlp().getTextEmbedder().getModelId());
        }
        if (modelId == null) {
            throw new IllegalStateException(
                    "inference4j.langchain4j.embedding-model.model-id (or "
                            + "inference4j.nlp.text-embedder.model-id) must be configured "
                            + "when embedding-model is enabled");
        }

        SentenceTransformerEmbedder.Builder embedderBuilder = SentenceTransformerEmbedder.builder()
                .modelSource(modelSource)
                .modelId(modelId);
        if (cfg.isNormalize()) {
            embedderBuilder.normalize();
        }
        if (cfg.getDimensions() != null) {
            embedderBuilder.dimensions(cfg.getDimensions());
        }
        if (cfg.getMaxLength() != null) {
            embedderBuilder.maxLength(cfg.getMaxLength());
        }
        if (cfg.getStride() != null) {
            embedderBuilder.stride(cfg.getStride());
        }

        EmbeddingInputType inputType = parseInputType(cfg.getDefaultInputType());
        SentenceTransformerEmbedder embedder = embedderBuilder.build();
        try {
            Inference4jEmbeddingModel.Builder modelBuilder = Inference4jEmbeddingModel.builder()
                    .embedder(embedder)
                    .defaultInputType(inputType);
            if (cfg.getQueryPrefix() != null) {
                modelBuilder.queryPrefix(cfg.getQueryPrefix());
            }
            if (cfg.getDocumentPrefix() != null) {
                modelBuilder.documentPrefix(cfg.getDocumentPrefix());
            }
            if (cfg.getDimension() != null) {
                modelBuilder.dimension(cfg.getDimension());
            }
            String responseModelName = nonBlankOrNull(cfg.getResponseModelName());
            modelBuilder.modelName(responseModelName != null ? responseModelName : modelId);
            return modelBuilder.build();
        } catch (RuntimeException ex) {
            embedder.close();
            throw ex;
        }
    }

    @Singleton
    @Requires(property = "inference4j.langchain4j.scoring-model.enabled", value = "true")
    @Requires(missingBeans = ScoringModel.class)
    public Inference4jScoringModel scoringModel(BeanContext beanContext, SearchReranker reranker) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        return new Inference4jScoringModel(reranker);
    }

    @Singleton
    @Requires(property = "inference4j.langchain4j.prompt-injection-guardrail.enabled", value = "true")
    @Requires(missingBeans = Inference4jPromptInjectionGuardrail.class)
    public Inference4jPromptInjectionGuardrail promptInjectionGuardrail(
            BeanContext beanContext,
            PromptInjectionDetector detector) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        return new Inference4jPromptInjectionGuardrail(detector);
    }

    @Singleton
    @Requires(property = "inference4j.langchain4j.pii-redactor.enabled", value = "true")
    @Requires(missingBeans = Inference4jPiiRedactor.class)
    public Inference4jPiiRedactor piiRedactor(BeanContext beanContext, Inference4jProperties properties) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        PiiRedactorProperties cfg = properties.getLangchain4j().getPiiRedactor();
        NamedEntityRecognizer recognizer = cfg.getSource() == PiiSource.NAMED_ENTITY_RECOGNIZER
                ? beanContext.getBean(NamedEntityRecognizer.class)
                : adaptZeroShot(beanContext.getBean(ZeroShotEntityRecognizer.class), cfg.getLabels());
        return buildPiiRedactor(recognizer, cfg);
    }

    @Singleton
    @Requires(beans = Inference4jPiiRedactor.class)
    @Requires(missingBeans = TextSegmentTransformer.class)
    public TextSegmentTransformer textSegmentTransformer(Inference4jPiiRedactor redactor) {
        return redactor.asTextSegmentTransformer();
    }

    @Singleton
    @Named("inference4j-audio")
    @Requires(property = "inference4j.langchain4j.audio-document-parser.enabled", value = "true")
    @Requires(missingBeans = Inference4jAudioDocumentParser.class)
    public Inference4jAudioDocumentParser audioDocumentParser(
            BeanContext beanContext,
            Inference4jProperties properties,
            SpeechRecognizer recognizer) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        Inference4jAudioDocumentParser.Builder builder = Inference4jAudioDocumentParser.builder()
                .recognizer(recognizer);
        Integer mergeSegments = properties.getLangchain4j().getAudioDocumentParser().getMergeSegments();
        if (mergeSegments != null) {
            builder.mergeSegments(mergeSegments);
        }
        return builder.build();
    }

    private static NamedEntityRecognizer adaptZeroShot(ZeroShotEntityRecognizer zeroShot, List<String> fallbackLabels) {
        List<String> labels = fallbackLabels == null ? List.of() : fallbackLabels;
        return new NamedEntityRecognizer() {
            @Override
            public List<NamedEntity> recognize(String text) {
                if (zeroShot instanceof NamedEntityRecognizer ner) {
                    return ner.recognize(text);
                }
                if (!labels.isEmpty()) {
                    return zeroShot.recognize(text, labels);
                }
                throw new IllegalStateException(
                        "Configured ZeroShotEntityRecognizer does not implement NamedEntityRecognizer. "
                                + "Set inference4j.langchain4j.pii-redactor.labels or use "
                                + "inference4j.langchain4j.pii-redactor.source=named-entity-recognizer.");
            }

            @Override
            public void close() {
                // The injected ZeroShotEntityRecognizer bean owns its lifecycle.
            }
        };
    }

    private static Inference4jPiiRedactor buildPiiRedactor(NamedEntityRecognizer recognizer, PiiRedactorProperties cfg) {
        Inference4jPiiRedactor.Builder builder = Inference4jPiiRedactor.builder()
                .recognizer(recognizer);
        if (cfg.getLabels() != null && !cfg.getLabels().isEmpty()) {
            builder.labels(cfg.getLabels());
        }
        if (cfg.getMinScore() != null) {
            builder.minScore(cfg.getMinScore());
        }
        cfg.getLabelMinScores().forEach(builder::minScore);
        if (cfg.getKeepPatterns() != null) {
            cfg.getKeepPatterns().forEach(p -> builder.keep(Pattern.compile(p)));
        }
        return builder.build();
    }

    static EmbeddingInputType parseInputType(String value) {
        try {
            return EmbeddingInputType.valueOf(value.trim().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException | NullPointerException ex) {
            throw new IllegalArgumentException(
                    "Unknown inference4j.langchain4j.embedding-model.default-input-type '" + value
                            + "'. Supported: [QUERY, DOCUMENT]", ex);
        }
    }

    private static String nonBlankOrNull(String value) {
        return value != null && !value.isBlank() ? value : null;
    }
}
