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
package io.github.inference4j.genai;

import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import io.github.inference4j.generation.GenerativeModel;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.model.ResolvedModel;

import java.nio.file.Path;
import java.util.List;

/**
 * Factory for preconfigured {@link GenerativeModel} instances for generative AI models.
 *
 * <p>Each factory method returns a {@link GenerativeModel} that encapsulates the model
 * repository, required files, download logic, and chat template. Use these with
 * {@link TextGenerator} or
 * {@link VisionLanguageModel}:
 *
 * <pre>{@code
 * try (var gen = TextGenerator.builder()
 *         .model(ModelSources.phi3Mini())
 *         .build()) {
 *     gen.generate("Hello!");
 * }
 * }</pre>
 *
 * @see TextGenerator
 * @see VisionLanguageModel
 */
public final class ModelSources {

    private ModelSources() {
    }

    /**
     * Phi-3 Mini 4K Instruct (INT4, ~2.7 GB).
     *
     * <p>3.8B-parameter lightweight model from Microsoft, quantized to INT4
     * for CPU inference. Hosted at {@code inference4j/phi-3-mini-4k-instruct}.
     *
     * @return a preconfigured generative model for Phi-3 Mini
     */
    public static GenerativeModel phi3Mini() {
        return new GenerativeModel(
                preconfigured("inference4j/phi-3-mini-4k-instruct", List.of(
                        "genai_config.json",
                        "config.json",
                        "phi3-mini-4k-instruct-cpu-int4-rtn-block-32-acc-level-4.onnx",
                        "phi3-mini-4k-instruct-cpu-int4-rtn-block-32-acc-level-4.onnx.data",
                        "tokenizer.json",
                        "tokenizer.model",
                        "tokenizer_config.json",
                        "special_tokens_map.json",
                        "added_tokens.json"
                )),
                PresetChatTemplates.phi3()
        );
    }

    /**
     * DeepSeek-R1-Distill-Qwen-1.5B (INT4, ~1 GB).
     *
     * <p>1.5B-parameter reasoning model distilled from DeepSeek-R1, quantized
     * to INT4 for CPU inference. Hosted at {@code inference4j/deepseek-r1-distill-qwen-1.5b}.
     *
     * @return a preconfigured generative model for DeepSeek-R1 1.5B
     */
    public static GenerativeModel deepSeekR1_1_5B() {
        return new GenerativeModel(
                preconfigured("inference4j/deepseek-r1-distill-qwen-1.5b", List.of(
                        "genai_config.json",
                        "model.onnx",
                        "model.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "special_tokens_map.json"
                )),
                PresetChatTemplates.deepSeekR1()
        );
    }

    /**
     * Phi-3.5 Vision Instruct (INT4, ~3.3 GB).
     *
     * <p>4.2B-parameter multimodal model from Microsoft that accepts images and
     * text prompts to generate text output. Quantized to INT4 for CPU inference.
     * Hosted at {@code inference4j/phi-3.5-vision-instruct}.
     *
     * @return a preconfigured generative model for Phi-3.5 Vision
     */
    public static GenerativeModel phi3Vision() {
        return new GenerativeModel(
                preconfigured("inference4j/phi-3.5-vision-instruct", List.of(
                        "genai_config.json",
                        "processor_config.json",
                        "phi-3.5-v-instruct-text.onnx",
                        "phi-3.5-v-instruct-text.onnx.data",
                        "phi-3.5-v-instruct-embedding.onnx",
                        "phi-3.5-v-instruct-embedding.onnx.data",
                        "phi-3.5-v-instruct-vision.onnx",
                        "phi-3.5-v-instruct-vision.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "special_tokens_map.json"
                )),
                PresetChatTemplates.phi3Vision(),
                4096
        );
    }

    /**
     * Qwen3-VL-2B Instruct (INT4, ~1.4 GB).
     *
     * <p>2B-parameter multimodal model from Alibaba (Apache-2.0) that accepts an image and a text
     * prompt and generates text output: image description, visual Q&amp;A and reading text in images.
     * Quantized to INT4 for CPU inference. Hosted at {@code inference4j/qwen3-vl-2b-instruct}.
     *
     * <p>Images are resized to at most 1,310,720 pixels (about 1,280 image tokens), so a phone photo
     * fits the preset's default {@code maxLength} of 2048 and prefill stays in seconds on a CPU. The upstream limit is
     * 12.8 megapixels; to use it, load the model from a local directory with your own
     * {@code processor_config.json}.
     *
     * @return a preconfigured generative model for Qwen3-VL-2B
     */
    public static GenerativeModel qwen3Vl2B() {
        return new GenerativeModel(
                preconfigured("inference4j/qwen3-vl-2b-instruct", List.of(
                        "genai_config.json",
                        "processor_config.json",
                        "text.onnx",
                        "text.onnx.data",
                        "embedding.onnx",
                        "embedding.onnx.data",
                        "vision.onnx",
                        "vision.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "chat_template.jinja"
                )),
                PresetChatTemplates.qwen3Vl(),
                2048
        );
    }

    /**
     * Qwen3-0.6B (INT4, ~0.4 GB).
     *
     * <p>Small multilingual model from Alibaba (Apache-2.0), quantized to INT4 for CPU inference.
     * Hosted at {@code inference4j/qwen3-0.6b}. Uses Qwen3's non-thinking mode: the template
     * closes an empty {@code <think>} block, so the model answers directly instead of writing out
     * its reasoning first, as Qwen's {@code enable_thinking=False} does.
     *
     * @return a preconfigured generative model for Qwen3-0.6B
     */
    public static GenerativeModel qwen3_0_6B() {
        return new GenerativeModel(
                preconfigured("inference4j/qwen3-0.6b", List.of(
                        "genai_config.json",
                        "model.onnx",
                        "model.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json"
                )),
                PresetChatTemplates.qwen3NonThinking()
        );
    }

    /**
     * SmolLM3-3B (INT4, ~2 GB).
     *
     * <p>3B-parameter model from Hugging Face (Apache-2.0), quantized to INT4 for CPU inference.
     * Hosted at {@code inference4j/smollm3-3b}. Uses SmolLM3's non-thinking mode
     * ({@code /no_think}): the model answers directly instead of writing out its reasoning first.
     *
     * @return a preconfigured generative model for SmolLM3-3B
     */
    public static GenerativeModel smolLM3_3B() {
        return new GenerativeModel(
                preconfigured("inference4j/smollm3-3b", List.of(
                        "genai_config.json",
                        "model.onnx",
                        "model.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json"
                )),
                PresetChatTemplates.smolLM3NonThinking()
        );
    }

    /**
     * Phi-4-mini-instruct (INT4, ~4.9 GB).
     *
     * <p>3.8B-parameter model from Microsoft (MIT), quantized to INT4 for CPU inference, with a
     * 128K-token context. Hosted at {@code inference4j/phi-4-mini-instruct}.
     *
     * @return a preconfigured generative model for Phi-4-mini
     */
    public static GenerativeModel phi4Mini() {
        return new GenerativeModel(
                preconfigured("inference4j/phi-4-mini-instruct", List.of(
                        "genai_config.json",
                        "model.onnx",
                        "model.onnx.data",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "added_tokens.json",
                        "special_tokens_map.json"
                )),
                PresetChatTemplates.phi4()
        );
    }

    private static ModelSource preconfigured(String repoId, List<String> requiredFiles) {
        return new PresetSource(repoId, requiredFiles);
    }

    /** A preset's files from the default Hub source, whatever model id is asked for. */
    private record PresetSource(String repoId, List<String> requiredFiles) implements ModelSource {

        @Override
        public Path resolve(String modelId) {
            return HuggingFaceModelSource.defaultInstance().resolve(repoId, requiredFiles);
        }

        @Override
        public ResolvedModel open(String modelId) {
            return HuggingFaceModelSource.defaultInstance().open(repoId, requiredFiles);
        }
    }

}
