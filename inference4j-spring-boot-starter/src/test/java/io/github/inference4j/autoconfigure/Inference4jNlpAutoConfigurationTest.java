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

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

import io.github.inference4j.exception.InputTooLongException;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.DecisionRequest;
import io.github.inference4j.nlp.Decisions;
import io.github.inference4j.nlp.GliclassDecisionModel;
import io.github.inference4j.nlp.NamedEntity;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.QueryDocumentPair;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassification;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.YesNoQuestion;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

class Inference4jNlpAutoConfigurationTest {

	private final ApplicationContextRunner runner = new ApplicationContextRunner()
		.withConfiguration(AutoConfigurations.of(Inference4jNlpAutoConfiguration.class));

	/**
	 * Seeds the model cache that the build points {@code inference4j.cache.dir} at with a stub bge reranker under
	 * its default id: its logit is {@code 0.001 * sum(id * (position + 1))} over the tokens, and its tokenizer maps
	 * {@code <s>} 0, {@code <pad>} 1, {@code </s>} 2, {@code <unk>} 3 and the words {@code a} to {@code f} to 4
	 * to 9. The custom ids get an unreadable model, so no test downloads anything.
	 */
	@BeforeAll
	static void seedModelCache() throws IOException {
		Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
		for (String modelId : List.of("inference4j/bge-reranker-v2-m3", "inference4j/gliclass-v4-edge",
				"acme/custom-bge", "acme/custom-minilm", "acme/custom-decision")) {
			deleteRecursively(cache.resolve("hub/models--" + modelId.replace("/", "--")));
		}
		Path decision = Files.createDirectories(cache.resolve("inference4j/gliclass-v4-edge"));
		try (InputStream stub = Inference4jNlpAutoConfigurationTest.class.getResourceAsStream("/decision-stub.onnx")) {
			Files.copy(stub, decision.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
		}
		Files.writeString(decision.resolve("tokenizer.json"), DECISION_TOKENIZER, StandardCharsets.UTF_8);
		Path customDecision = Files.createDirectories(cache.resolve("acme/custom-decision"));
		Files.writeString(customDecision.resolve("model.onnx"), "not an onnx model", StandardCharsets.UTF_8);
		Files.writeString(customDecision.resolve("tokenizer.json"), DECISION_TOKENIZER, StandardCharsets.UTF_8);
		Path bge = Files.createDirectories(cache.resolve("inference4j/bge-reranker-v2-m3"));
		try (InputStream stub = Inference4jNlpAutoConfigurationTest.class.getResourceAsStream("/reranker-stub.onnx")) {
			Files.copy(stub, bge.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
		}
		Files.writeString(bge.resolve("tokenizer.json"), BGE_TOKENIZER, StandardCharsets.UTF_8);
		Path customBge = Files.createDirectories(cache.resolve("acme/custom-bge"));
		Files.writeString(customBge.resolve("model.onnx"), "not an onnx model", StandardCharsets.UTF_8);
		Files.writeString(customBge.resolve("tokenizer.json"), BGE_TOKENIZER, StandardCharsets.UTF_8);
		Path customMiniLm = Files.createDirectories(cache.resolve("acme/custom-minilm"));
		Files.writeString(customMiniLm.resolve("model.onnx"), "not an onnx model", StandardCharsets.UTF_8);
		Files.writeString(customMiniLm.resolve("vocab.txt"), "[PAD]\n[UNK]\n[CLS]\n[SEP]\n", StandardCharsets.UTF_8);
	}

	@Test
	void noBeansWhenDisabled() {
		runner.run(ctx -> {
			assertThat(ctx).doesNotHaveBean(TextClassifier.class);
			assertThat(ctx).doesNotHaveBean(TextEmbedder.class);
			assertThat(ctx).doesNotHaveBean(SearchReranker.class);
			assertThat(ctx).doesNotHaveBean(NamedEntityRecognizer.class);
			assertThat(ctx).doesNotHaveBean(DecisionModel.class);
		});
	}

	@Test
	void noBeansWhenEnabledSetToFalse() {
		runner.withPropertyValues(
				"inference4j.nlp.text-classifier.enabled=false",
				"inference4j.nlp.text-embedder.enabled=false",
				"inference4j.nlp.search-reranker.enabled=false",
				"inference4j.nlp.named-entity-recognizer.enabled=false",
				"inference4j.nlp.decision-model.enabled=false")
			.run(ctx -> {
				assertThat(ctx).doesNotHaveBean(TextClassifier.class);
				assertThat(ctx).doesNotHaveBean(TextEmbedder.class);
				assertThat(ctx).doesNotHaveBean(SearchReranker.class);
				assertThat(ctx).doesNotHaveBean(NamedEntityRecognizer.class);
				assertThat(ctx).doesNotHaveBean(DecisionModel.class);
			});
	}

	@Test
	void beansAreLazyWhenEnabled() {
		runner.withPropertyValues(
				"inference4j.nlp.text-classifier.enabled=true",
				"inference4j.nlp.text-embedder.enabled=true",
				"inference4j.nlp.text-embedder.model-id=test/model",
				"inference4j.nlp.search-reranker.enabled=true",
				"inference4j.nlp.named-entity-recognizer.enabled=true")
			.run(ctx -> {
				assertThat(ctx.getBeanFactory().getBeanDefinition("textClassifier").isLazyInit()).isTrue();
				assertThat(ctx.getBeanFactory().getBeanDefinition("textEmbedder").isLazyInit()).isTrue();
				assertThat(ctx.getBeanFactory().getBeanDefinition("searchReranker").isLazyInit()).isTrue();
				assertThat(ctx.getBeanFactory().getBeanDefinition("namedEntityRecognizer").isLazyInit()).isTrue();
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredTextClassifier() {
		runner.withPropertyValues("inference4j.nlp.text-classifier.enabled=true")
			.withUserConfiguration(CustomTextClassifierConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(TextClassifier.class);
				assertThat(ctx).getBean(TextClassifier.class).isSameAs(CustomTextClassifierConfig.INSTANCE);
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredTextEmbedder() {
		runner.withPropertyValues("inference4j.nlp.text-embedder.enabled=true")
			.withUserConfiguration(CustomTextEmbedderConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(TextEmbedder.class);
				assertThat(ctx).getBean(TextEmbedder.class).isSameAs(CustomTextEmbedderConfig.INSTANCE);
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredSearchReranker() {
		runner.withPropertyValues("inference4j.nlp.search-reranker.enabled=true")
			.withUserConfiguration(CustomSearchRerankerConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(SearchReranker.class);
				assertThat(ctx).getBean(SearchReranker.class).isSameAs(CustomSearchRerankerConfig.INSTANCE);
			});
	}

	@Test
	void searchRerankerDefaultsToMiniLm() {
		runner.withPropertyValues(
				"inference4j.nlp.search-reranker.enabled=true",
				"inference4j.nlp.search-reranker.model-id=acme/custom-minilm")
			.run(ctx -> assertThatThrownBy(() -> ctx.getBean(SearchReranker.class))
				.hasStackTraceContaining(ModelLoadException.class.getName() + ": Failed to load model from")
				.hasStackTraceContaining("models--acme--custom-minilm")
				.hasStackTraceContaining("MiniLMSearchReranker$Builder"));
	}

	@Test
	void bgeModelBuildsBgeSearchRerankerWithItsOwnDefaultModel() {
		runner.withPropertyValues(
				"inference4j.nlp.search-reranker.enabled=true",
				"inference4j.nlp.search-reranker.model=bge")
			.run(ctx -> {
				SearchReranker reranker = ctx.getBean(SearchReranker.class);
				assertThat(reranker).isInstanceOf(BgeSearchReranker.class);
				// <s> a b </s></s> c </s>: 0.001 * (0 + 8 + 15 + 8 + 10 + 36 + 14) = 0.091
				assertThat(reranker.score("a b", "c")).isCloseTo((float) (1 / (1 + Math.exp(-0.091))), within(1e-6f));
			});
	}

	@Test
	void bgeModelLoadsTheConfiguredModelId() {
		runner.withPropertyValues(
				"inference4j.nlp.search-reranker.enabled=true",
				"inference4j.nlp.search-reranker.model=bge",
				"inference4j.nlp.search-reranker.model-id=acme/custom-bge")
			.run(ctx -> assertThatThrownBy(() -> ctx.getBean(SearchReranker.class))
				.hasStackTraceContaining(ModelLoadException.class.getName() + ": Failed to load model from")
				.hasStackTraceContaining("models--acme--custom-bge")
				.hasStackTraceContaining("BgeSearchReranker$Builder"));
	}

	@Test
	void userBeanOverridesAutoConfiguredNamedEntityRecognizer() {
		runner.withPropertyValues("inference4j.nlp.named-entity-recognizer.enabled=true")
			.withUserConfiguration(CustomNamedEntityRecognizerConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(NamedEntityRecognizer.class);
				assertThat(ctx).getBean(NamedEntityRecognizer.class).isSameAs(CustomNamedEntityRecognizerConfig.INSTANCE);
			});
	}

	@Test
	void decisionModelIsLazyAndRunsWithDefaultModel() {
		runner.withPropertyValues("inference4j.nlp.decision-model.enabled=true")
			.run(ctx -> {
				assertThat(ctx.getBeanFactory().getBeanDefinition("decisionModel").isLazyInit()).isTrue();
				DecisionModel model = ctx.getBean(DecisionModel.class);
				assertThat(model).isInstanceOf(GliclassDecisionModel.class);
				assertThat(model.decide("a b", ChoiceQuestion.of("a", "b", "f")).choice()).isEqualTo("f");
			});
	}

	@Test
	void decisionModelForwardsMaxLengthAndYesNoThreshold() {
		runner.withPropertyValues(
				"inference4j.nlp.decision-model.enabled=true",
				"inference4j.nlp.decision-model.max-length=10",
				"inference4j.nlp.decision-model.yes-no-threshold=0.95")
			.run(ctx -> {
				DecisionModel model = ctx.getBean(DecisionModel.class);
				// softmax(1.3, 0.8) ~= 0.622 < 0.95
				assertThat(model.decide("c", YesNoQuestion.of("b", "f", "a")).value()).isFalse();
				assertThatThrownBy(() -> model.decide("a", ChoiceQuestion.of("a b c d e", "b", "f")))
					.isInstanceOf(InputTooLongException.class);
			});
	}

	@Test
	void decisionModelLoadsConfiguredModelIdAndThreshold() {
		runner.withPropertyValues(
				"inference4j.nlp.decision-model.enabled=true",
				"inference4j.nlp.decision-model.model-id=acme/custom-decision",
				"inference4j.nlp.decision-model.max-length=1024",
				"inference4j.nlp.decision-model.yes-no-threshold=0.7")
			.run(ctx -> assertThatThrownBy(() -> ctx.getBean(DecisionModel.class))
				.hasStackTraceContaining(ModelLoadException.class.getName() + ": Failed to load model from")
				.hasStackTraceContaining("models--acme--custom-decision")
				.hasStackTraceContaining("GliclassDecisionModel$Builder"));
	}

	@Test
	void userBeanOverridesAutoConfiguredDecisionModel() {
		runner.withPropertyValues("inference4j.nlp.decision-model.enabled=true")
			.withUserConfiguration(CustomDecisionModelConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(DecisionModel.class);
				assertThat(ctx).getBean(DecisionModel.class).isSameAs(CustomDecisionModelConfig.INSTANCE);
			});
	}

	private static void deleteRecursively(Path dir) throws IOException {
		if (!Files.exists(dir)) {
			return;
		}
		try (Stream<Path> paths = Files.walk(dir)) {
			for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
				Files.delete(path);
			}
		}
	}

	private static final String SPECIAL_TOKEN = """
			{"id": %d, "content": "%s", "single_word": false, "lstrip": false, "rstrip": false, \
			"normalized": false, "special": true}""";

	/** An XLM-RoBERTa-style Unigram tokenizer.json with the words a to f, laid out like bge-reranker-v2-m3's. */
	private static final String BGE_TOKENIZER = """
			{
			  "version": "1.0",
			  "added_tokens": [%s, %s, %s, %s],
			  "normalizer": null,
			  "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
			  "post_processor": {
			    "type": "TemplateProcessing",
			    "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
			               {"SpecialToken": {"id": "</s>", "type_id": 0}}],
			    "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
			             {"SpecialToken": {"id": "</s>", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}},
			             {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
			    "special_tokens": {
			      "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
			      "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}
			    }
			  },
			  "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
			    ["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0],
			    ["\u2581c", -1.0], ["\u2581d", -1.0], ["\u2581e", -1.0], ["\u2581f", -1.0]]}
			}
			""".formatted(SPECIAL_TOKEN.formatted(0, "<s>"), SPECIAL_TOKEN.formatted(1, "<pad>"),
			SPECIAL_TOKEN.formatted(2, "</s>"), SPECIAL_TOKEN.formatted(3, "<unk>"));

	private static final String DECISION_TOKENIZER = """
			{
			  "version": "1.0",
			  "added_tokens": [%s, %s, %s, %s, %s, %s, %s, %s],
			  "normalizer": {"type": "NFC"},
			  "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
			  "post_processor": {
			    "type": "TemplateProcessing",
			    "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
			               {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
			    "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
			             {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}},
			             {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
			    "special_tokens": {
			      "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
			      "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
			    }
			  },
			  "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
			    ["[PAD]", 0.0], ["[CLS]", 0.0], ["[SEP]", 0.0], ["[UNK]", 0.0], ["[MASK]", 0.0],
			    ["<unused_5>", -100.0], ["<unused_6>", -100.0], ["<unused_7>", -100.0],
			    ["\u2581a", -1.0], ["\u2581b", -1.0], ["\u2581c", -1.0], ["\u2581d", -1.0],
			    ["\u2581e", -1.0], ["\u2581f", -1.0]]}
			}
			""".formatted(SPECIAL_TOKEN.formatted(0, "[PAD]"), SPECIAL_TOKEN.formatted(1, "[CLS]"),
			SPECIAL_TOKEN.formatted(2, "[SEP]"), SPECIAL_TOKEN.formatted(3, "[UNK]"),
			SPECIAL_TOKEN.formatted(4, "[MASK]"), SPECIAL_TOKEN.formatted(5, "<<LABEL>>"),
			SPECIAL_TOKEN.formatted(6, "<<SEP>>"), SPECIAL_TOKEN.formatted(7, "<<EXAMPLE>>"));

	@Configuration(proxyBeanMethods = false)
	static class CustomDecisionModelConfig {

		static final DecisionModel INSTANCE = new DecisionModel() {
			@Override
			public Decisions decide(DecisionRequest request) {
				throw new UnsupportedOperationException();
			}

			@Override
			public void close() {
			}
		};

		@Bean
		DecisionModel decisionModel() {
			return INSTANCE;
		}

	}

	@Configuration(proxyBeanMethods = false)
	static class CustomNamedEntityRecognizerConfig {

		static final NamedEntityRecognizer INSTANCE = new NamedEntityRecognizer() {
			@Override
			public List<NamedEntity> recognize(String text) {
				return List.of();
			}

			@Override
			public void close() {
			}
		};

		@Bean
		NamedEntityRecognizer namedEntityRecognizer() {
			return INSTANCE;
		}

	}

	@Configuration(proxyBeanMethods = false)
	static class CustomTextClassifierConfig {

		static final TextClassifier INSTANCE = new TextClassifier() {
			@Override
			public List<TextClassification> classify(String text) {
				return List.of();
			}

			@Override
			public List<TextClassification> classify(String text, int topK) {
				return List.of();
			}

			@Override
			public void close() {
			}
		};

		@Bean
		TextClassifier textClassifier() {
			return INSTANCE;
		}

	}

	@Configuration(proxyBeanMethods = false)
	static class CustomTextEmbedderConfig {

		static final TextEmbedder INSTANCE = new TextEmbedder() {
			@Override
			public float[] encode(String text) {
				return new float[0];
			}

			@Override
			public List<float[]> encodeBatch(List<String> texts) {
				return List.of();
			}

			@Override
			public void close() {
			}
		};

		@Bean
		TextEmbedder textEmbedder() {
			return INSTANCE;
		}

	}

	@Configuration(proxyBeanMethods = false)
	static class CustomSearchRerankerConfig {

		static final SearchReranker INSTANCE = new SearchReranker() {
			@Override
			public Float run(QueryDocumentPair input) {
				return 0.0f;
			}

			@Override
			public void close() {
			}
		};

		@Bean
		SearchReranker searchReranker() {
			return INSTANCE;
		}

	}

}
