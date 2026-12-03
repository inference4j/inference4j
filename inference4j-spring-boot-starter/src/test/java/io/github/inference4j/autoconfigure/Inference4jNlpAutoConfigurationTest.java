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

import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.NamedEntity;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.QueryDocumentPair;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassification;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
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
		for (String modelId : List.of("inference4j/bge-reranker-v2-m3", "acme/custom-bge", "acme/custom-minilm")) {
			deleteRecursively(cache.resolve("hub/models--" + modelId.replace("/", "--")));
		}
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
		});
	}

	@Test
	void noBeansWhenEnabledSetToFalse() {
		runner.withPropertyValues(
				"inference4j.nlp.text-classifier.enabled=false",
				"inference4j.nlp.text-embedder.enabled=false",
				"inference4j.nlp.search-reranker.enabled=false",
				"inference4j.nlp.named-entity-recognizer.enabled=false")
			.run(ctx -> {
				assertThat(ctx).doesNotHaveBean(TextClassifier.class);
				assertThat(ctx).doesNotHaveBean(TextEmbedder.class);
				assertThat(ctx).doesNotHaveBean(SearchReranker.class);
				assertThat(ctx).doesNotHaveBean(NamedEntityRecognizer.class);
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
