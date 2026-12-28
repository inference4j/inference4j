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
package io.github.inference4j.autoconfigure;

import io.github.inference4j.autoconfigure.Inference4jProperties.DecisionModelProperties;
import io.github.inference4j.autoconfigure.Inference4jProperties.SearchRerankerProperties;
import io.github.inference4j.nlp.BertNerRecognizer;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.DistilBertTextClassifier;
import io.github.inference4j.nlp.GliclassDecisionModel;
import io.github.inference4j.nlp.MiniLMSearchReranker;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.SentenceTransformerEmbedder;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Lazy;

/**
 * Auto-configuration for inference4j NLP tasks.
 */
@AutoConfiguration
@ConditionalOnClass(DistilBertTextClassifier.class)
@EnableConfigurationProperties(Inference4jProperties.class)
public class Inference4jNlpAutoConfiguration {

	@Bean
	@Lazy
	@ConditionalOnMissingBean(TextClassifier.class)
	@ConditionalOnProperty(prefix = "inference4j.nlp.text-classifier", name = "enabled", havingValue = "true")
	public TextClassifier textClassifier(Inference4jProperties properties) {
		return DistilBertTextClassifier.builder()
			.modelId(properties.getNlp().getTextClassifier().getModelId())
			.build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(TextEmbedder.class)
	@ConditionalOnProperty(prefix = "inference4j.nlp.text-embedder", name = "enabled", havingValue = "true")
	public TextEmbedder textEmbedder(Inference4jProperties properties) {
		return SentenceTransformerEmbedder.builder()
			.modelId(properties.getNlp().getTextEmbedder().getModelId())
			.build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(SearchReranker.class)
	@ConditionalOnProperty(prefix = "inference4j.nlp.search-reranker", name = "enabled", havingValue = "true")
	public SearchReranker searchReranker(Inference4jProperties properties) {
		SearchRerankerProperties reranker = properties.getNlp().getSearchReranker();
		String modelId = reranker.getModelId();
		return switch (reranker.getModel()) {
			case MINILM -> MiniLMSearchReranker.builder().modelId(modelId).build();
			case BGE -> BgeSearchReranker.builder().modelId(modelId).build();
		};
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(NamedEntityRecognizer.class)
	@ConditionalOnProperty(prefix = "inference4j.nlp.named-entity-recognizer", name = "enabled", havingValue = "true")
	public NamedEntityRecognizer namedEntityRecognizer(Inference4jProperties properties) {
		return BertNerRecognizer.builder()
			.modelId(properties.getNlp().getNamedEntityRecognizer().getModelId())
			.build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(DecisionModel.class)
	@ConditionalOnProperty(prefix = "inference4j.nlp.decision-model", name = "enabled", havingValue = "true")
	public DecisionModel decisionModel(Inference4jProperties properties) {
		DecisionModelProperties decision = properties.getNlp().getDecisionModel();
		GliclassDecisionModel.Builder builder = GliclassDecisionModel.builder();
		if (decision.getModelId() != null && !decision.getModelId().isBlank()) {
			builder.modelId(decision.getModelId());
		}
		if (decision.getMaxLength() != null) {
			builder.maxLength(decision.getMaxLength());
		}
		if (decision.getYesNoThreshold() != null) {
			builder.yesNoThreshold(decision.getYesNoThreshold());
		}
		return builder.build();
	}

}
