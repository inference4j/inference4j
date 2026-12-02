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

import ai.onnxruntime.genai.GenAIException;
import ai.onnxruntime.genai.Generator;
import ai.onnxruntime.genai.GeneratorParams;
import ai.onnxruntime.genai.Images;
import ai.onnxruntime.genai.Model;
import ai.onnxruntime.genai.MultiModalProcessor;
import ai.onnxruntime.genai.NamedTensors;
import ai.onnxruntime.genai.TokenizerStream;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.genai.AbstractGenerativeTask;
import io.github.inference4j.generation.ChatTemplate;
import io.github.inference4j.generation.GenerationResult;
import io.github.inference4j.generation.GenerativeModel;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.model.ResolvedModel;

/**
 * Vision-language model backed by onnxruntime-genai.
 *
 * <p>Wraps onnxruntime-genai multimodal models that accept an image and a
 * text prompt and generate text output. Image preprocessing, vision encoding,
 * autoregressive decoding, KV cache, and sampling are all handled natively by
 * onnxruntime-genai's C++ layer. The chat template places the model's image
 * placeholder in the prompt, so a custom model needs a template that matches it.
 *
 * <p>Decoding is greedy by default, whatever the model's {@code genai_config.json}
 * says. A {@code temperature} above zero turns on sampling; {@code topK} and
 * {@code topP} left unset then fall back to the values in {@code genai_config.json},
 * except a {@code top_k} of 1 in a greedy-by-default config, which becomes 50 so
 * that sampling is not greedy in disguise.
 *
 * <h2>Describe an image</h2>
 * <pre>{@code
 * try (var vision = VisionLanguageModel.builder()
 *         .model(ModelSources.phi3Vision())
 *         .build()) {
 *     GenerationResult result = vision.generate(
 *             new VisionInput(Path.of("photo.jpg"), "Describe this image."));
 *     System.out.println(result.text());
 * }
 * }</pre>
 *
 * <h2>Ask a question about an image</h2>
 * <pre>{@code
 * try (var vision = VisionLanguageModel.builder()
 *         .model(ModelSources.phi3Vision())
 *         .build()) {
 *     vision.generate(
 *             new VisionInput(Path.of("chart.png"), "What trend does this chart show?"),
 *             token -> System.out.print(token));
 * }
 * }</pre>
 *
 * @see VisionInput
 * @see io.github.inference4j.genai.ModelSources#phi3Vision()
 */
public class VisionLanguageModel extends AbstractGenerativeTask<VisionInput, GenerationResult> {

	private final MultiModalProcessor processor;
	private final ChatTemplate chatTemplate;
	private final int maxLength;
	private final double temperature;
	private final int topK;
	private final double topP;

	VisionLanguageModel(Model model, MultiModalProcessor processor,
						ChatTemplate chatTemplate,
						int maxLength, double temperature, int topK, double topP) {
		this(model, null, processor, chatTemplate, maxLength, temperature, topK, topP);
	}

	VisionLanguageModel(Model model, ResolvedModel resolvedModel, MultiModalProcessor processor,
						ChatTemplate chatTemplate,
						int maxLength, double temperature, int topK, double topP) {
		super(model, resolvedModel);
		this.processor = processor;
		this.chatTemplate = chatTemplate;
		this.maxLength = maxLength;
		this.temperature = temperature;
		this.topK = topK;
		this.topP = topP;
	}

	public static Builder builder() {
		return new Builder();
	}

	@Override
	protected GeneratorParams createParams() throws GenAIException {
		GeneratorParams params = super.createParams();
		params.setSearchOption("max_length", maxLength);
		params.setSearchOption("do_sample", temperature > 0);
		if (temperature > 0) {
			params.setSearchOption("temperature", temperature);
		}
		if (topK > 0) {
			params.setSearchOption("top_k", topK);
		}
		if (topP > 0) {
			params.setSearchOption("top_p", topP);
		}
		return params;
	}

	@Override
	protected void prepareGenerator(VisionInput input, Generator generator) {
		try {
			try (Images images = new Images(input.imagePath().toString())) {
				String prompt = chatTemplate.format(input.prompt());
				try (NamedTensors inputs = processor.processImages(prompt, images)) {
					generator.setInputs(inputs);
				}
			}
		} catch (GenAIException e) {
			throw new InferenceException(
					"Failed to prepare vision generator: " + e.getMessage(), e);
		}
	}

	@Override
	protected TokenizerStream createStream() throws GenAIException {
		return processor.createStream();
	}

	@Override
	protected GenerationResult parseOutput(String generatedText, VisionInput input, int promptTokens,
										   int tokenCount, long durationMillis) {
		return new GenerationResult(generatedText.strip(), promptTokens, tokenCount,
				java.time.Duration.ofMillis(durationMillis));
	}

	@Override
	protected void closeResources() {
		processor.close();
	}

	/**
	 * Builder for {@link VisionLanguageModel}.
	 *
	 * <p>Minimal usage with a preconfigured model:
	 * <pre>{@code
	 * VisionLanguageModel vision = VisionLanguageModel.builder()
	 *         .model(ModelSources.phi3Vision())
	 *         .build();
	 * }</pre>
	 *
	 * <p>Custom model:
	 * <pre>{@code
	 * VisionLanguageModel vision = VisionLanguageModel.builder()
	 *         .modelId("my-org/my-vision-model")
	 *         .chatTemplate(msg -> "<|user|>\n<|image_1|>\n" + msg + "\n<|end|>\n<|assistant|>\n")
	 *         .build();
	 * }</pre>
	 */
	public static class Builder {

		private ModelSource modelSource;
		private ChatTemplate chatTemplate;
		private String modelId;
		/** The default maximum sequence length, for models that set none. */
		private static final int DEFAULT_MAX_LENGTH = 4096;

		private int maxLength;
		private int presetMaxLength;
		private double temperature = 0.0;
		private int topK = 0;
		private double topP = 0.0;
		private int intraOpThreads;

		// Package-private for testing
		Model model;
		MultiModalProcessor processor;

		public Builder model(GenerativeModel generativeModel) {
			this.modelSource = generativeModel.modelSource();
			this.chatTemplate = generativeModel.chatTemplate();
			this.presetMaxLength = generativeModel.defaultMaxLength();
			return this;
		}

		public Builder modelId(String modelId) {
			this.modelId = modelId;
			return this;
		}

		public Builder modelSource(ModelSource modelSource) {
			this.modelSource = modelSource;
			return this;
		}

		public Builder chatTemplate(ChatTemplate chatTemplate) {
			this.chatTemplate = chatTemplate;
			return this;
		}

		/**
		 * The maximum sequence length in tokens: the image tokens, the prompt and the answer together.
		 * onnxruntime-genai reserves the key/value cache for the full length when generation starts, so a higher
		 * value costs memory on every call (about 0.22 MB per token for Qwen3-VL-2B). When not set, the preset's
		 * default applies (2048 for Qwen3-VL-2B, whose prompts reach about 1,300 tokens; 4096 for Phi-3.5 Vision,
		 * whose prompts reach about 2,500), or 4096 for other models.
		 */
		public Builder maxLength(int maxLength) {
			if (maxLength < 1) {
				throw new IllegalArgumentException("maxLength must be at least 1");
			}
			this.maxLength = maxLength;
			return this;
		}

		public Builder temperature(double temperature) {
			this.temperature = temperature;
			return this;
		}

		public Builder topK(int topK) {
			this.topK = topK;
			return this;
		}

		public Builder topP(double topP) {
			this.topP = topP;
			return this;
		}

		/**
		 * Limits each ONNX Runtime session of the model to {@code intraOpThreads} threads. Defaults to ONNX
		 * Runtime's choice, which uses every core.
		 */
		public Builder intraOpThreads(int intraOpThreads) {
			if (intraOpThreads < 1) {
				throw new IllegalArgumentException("intraOpThreads must be at least 1");
			}
			this.intraOpThreads = intraOpThreads;
			return this;
		}

		public VisionLanguageModel build() {
			int maxLength = this.maxLength > 0 ? this.maxLength
					: presetMaxLength > 0 ? presetMaxLength : DEFAULT_MAX_LENGTH;
			if (model == null) {
				if (modelSource == null && modelId == null) {
					throw new IllegalStateException(
							"model is required — use model(...) with a preset from ModelSources "
									+ "or provide modelId + chatTemplate");
				}
				if (chatTemplate == null) {
					throw new IllegalStateException(
							"chatTemplate is required — use model(...) with a preset from ModelSources "
									+ "or provide a chatTemplate alongside modelSource/modelId");
				}
				return load(modelSource, modelId, null, intraOpThreads, "vision model",
						(m, lease, files) -> new VisionLanguageModel(m, lease, files.track(new MultiModalProcessor(m)),
								chatTemplate, maxLength, temperature, topK, topP));
			}
			return new VisionLanguageModel(model, processor, chatTemplate,
					maxLength, temperature, topK, topP);
		}
	}
}
