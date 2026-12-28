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

import io.github.inference4j.micronaut.Inference4jProperties.DecisionModelProperties;
import io.github.inference4j.micronaut.Inference4jProperties.PromptInjectionDetectorProperties;
import io.github.inference4j.micronaut.Inference4jProperties.SearchRerankerProperties;
import io.github.inference4j.micronaut.Inference4jProperties.ZeroShotEntityRecognizerProperties;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.nlp.BertNerRecognizer;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.DebertaPromptInjectionDetector;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.DistilBertTextClassifier;
import io.github.inference4j.nlp.GliclassDecisionModel;
import io.github.inference4j.nlp.GlinerEntityRecognizer;
import io.github.inference4j.nlp.MiniLMSearchReranker;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.SentenceTransformerEmbedder;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for inference4j NLP tasks.
 */
@Factory
@Requires(classes = DistilBertTextClassifier.class)
public class Inference4jNlpFactory {

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.nlp.text-classifier.enabled", value = "true")
    @Requires(missingBeans = TextClassifier.class)
    public TextClassifier textClassifier(Inference4jProperties properties, ModelSource modelSource) {
        return DistilBertTextClassifier.builder()
                .modelSource(modelSource)
                .modelId(properties.getNlp().getTextClassifier().getModelId())
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.nlp.text-embedder.enabled", value = "true")
    @Requires(missingBeans = TextEmbedder.class)
    public TextEmbedder textEmbedder(Inference4jProperties properties, ModelSource modelSource) {
        String modelId = properties.getNlp().getTextEmbedder().getModelId();
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalStateException(
                    "inference4j.nlp.text-embedder.model-id must be configured when text-embedder is enabled");
        }
        return SentenceTransformerEmbedder.builder()
                .modelSource(modelSource)
                .modelId(modelId)
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.nlp.search-reranker.enabled", value = "true")
    @Requires(missingBeans = SearchReranker.class)
    public SearchReranker searchReranker(Inference4jProperties properties, ModelSource modelSource) {
        SearchRerankerProperties reranker = properties.getNlp().getSearchReranker();
        String modelId = reranker.getModelId();
        return switch (reranker.getModel()) {
            case MINILM -> MiniLMSearchReranker.builder()
                    .modelSource(modelSource)
                    .modelId(modelId)
                    .build();
            case BGE -> BgeSearchReranker.builder()
                    .modelSource(modelSource)
                    .modelId(modelId)
                    .build();
        };
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.nlp.named-entity-recognizer.enabled", value = "true")
    @Requires(missingBeans = NamedEntityRecognizer.class)
    public NamedEntityRecognizer namedEntityRecognizer(Inference4jProperties properties, ModelSource modelSource) {
        return BertNerRecognizer.builder()
                .modelSource(modelSource)
                .modelId(properties.getNlp().getNamedEntityRecognizer().getModelId())
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close", typed = PromptInjectionDetector.class)
    @Requires(property = "inference4j.nlp.prompt-injection-detector.enabled", value = "true")
    @Requires(missingBeans = PromptInjectionDetector.class)
    public PromptInjectionDetector promptInjectionDetector(Inference4jProperties properties, ModelSource modelSource) {
        PromptInjectionDetectorProperties cfg = properties.getNlp().getPromptInjectionDetector();
        DebertaPromptInjectionDetector.Builder builder = DebertaPromptInjectionDetector.builder()
                .modelSource(modelSource);
        if (cfg.getModelId() != null && !cfg.getModelId().isBlank()) {
            builder.modelId(cfg.getModelId());
        }
        if (cfg.getInjectionLabel() != null && !cfg.getInjectionLabel().isBlank()) {
            builder.injectionLabel(cfg.getInjectionLabel());
        }
        if (cfg.getThreshold() != null) {
            builder.threshold(cfg.getThreshold());
        }
        if (cfg.getMaxLength() != null) {
            builder.maxLength(cfg.getMaxLength());
        }
        if (cfg.getStride() != null) {
            builder.stride(cfg.getStride());
        }
        return builder.build();
    }

    @Singleton
    @Bean(preDestroy = "close", typed = ZeroShotEntityRecognizer.class)
    @Requires(property = "inference4j.nlp.zero-shot-entity-recognizer.enabled", value = "true")
    @Requires(missingBeans = ZeroShotEntityRecognizer.class)
    public ZeroShotEntityRecognizer zeroShotEntityRecognizer(
            Inference4jProperties properties, ModelSource modelSource) {
        ZeroShotEntityRecognizerProperties cfg = properties.getNlp().getZeroShotEntityRecognizer();
        GlinerEntityRecognizer.Builder builder = switch (cfg.getPreset()) {
            case PII -> GlinerEntityRecognizer.pii();
            case SMALL -> GlinerEntityRecognizer.small();
        };
        builder.modelSource(modelSource);
        if (cfg.getModelId() != null && !cfg.getModelId().isBlank()) {
            builder.modelId(cfg.getModelId());
        }
        if (cfg.getLabels() != null && !cfg.getLabels().isEmpty()) {
            builder.labels(cfg.getLabels());
        }
        if (cfg.getThreshold() != null) {
            builder.threshold(cfg.getThreshold());
        }
        if (cfg.getMultiLabel() != null) {
            builder.multiLabel(cfg.getMultiLabel());
        }
        if (cfg.getStride() != null) {
            builder.stride(cfg.getStride());
        }
        return builder.build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.nlp.decision-model.enabled", value = "true")
    @Requires(missingBeans = DecisionModel.class)
    public DecisionModel decisionModel(Inference4jProperties properties, ModelSource modelSource) {
        DecisionModelProperties cfg = properties.getNlp().getDecisionModel();
        GliclassDecisionModel.Builder builder = GliclassDecisionModel.builder()
                .modelSource(modelSource);
        if (cfg.getModelId() != null && !cfg.getModelId().isBlank()) {
            builder.modelId(cfg.getModelId());
        }
        if (cfg.getMaxLength() != null) {
            builder.maxLength(cfg.getMaxLength());
        }
        if (cfg.getYesNoThreshold() != null) {
            builder.yesNoThreshold(cfg.getYesNoThreshold());
        }
        return builder.build();
    }
}
