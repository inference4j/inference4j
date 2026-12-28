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

import java.util.Locale;
import java.util.Map;
import java.util.function.Supplier;

import io.github.inference4j.genai.ModelSources;
import io.github.inference4j.genai.audio.WhisperSpeechModel;
import io.github.inference4j.genai.audio.WhisperTask;
import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import io.github.inference4j.generation.GenerativeModel;
import io.github.inference4j.micronaut.Inference4jProperties.TextGeneratorProperties;
import io.github.inference4j.micronaut.Inference4jProperties.VisionLanguageProperties;
import io.github.inference4j.micronaut.Inference4jProperties.WhisperProperties;
import io.github.inference4j.model.ModelSource;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for the generative models of {@code inference4j-genai}, active only when that module is on the
 * classpath.
 *
 * <p>{@link WhisperSpeechModel} implements {@link io.github.inference4j.audio.SpeechRecognizer}; when Whisper is
 * enabled, {@link NotOverriddenByWhisperCondition} backs off {@code Wav2Vec2Recognizer} automatically.
 */
@Factory
@Requires(classes = TextGenerator.class)
public class Inference4jGenaiFactory {

    static final Map<String, Supplier<GenerativeModel>> TEXT_MODELS = Map.of(
            "phi-3-mini", ModelSources::phi3Mini,
            "phi-4-mini", ModelSources::phi4Mini,
            "deepseek-r1-1.5b", ModelSources::deepSeekR1_1_5B,
            "qwen3-0.6b", ModelSources::qwen3_0_6B,
            "smollm3-3b", ModelSources::smolLM3_3B);

    static final Map<String, Supplier<GenerativeModel>> VISION_MODELS = Map.of(
            "phi-3.5-vision", ModelSources::phi3Vision,
            "qwen3-vl-2b", ModelSources::qwen3Vl2B);

    /**
     * Builds a {@link TextGenerator} from a preset in {@link #TEXT_MODELS}.
     *
     * <p>Note: preset {@link GenerativeModel} instances resolve weights through
     * {@code HuggingFaceModelSource.defaultInstance()}; to use a custom {@link ModelSource}, define your own bean.
     */
    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.genai.text-generator.enabled", value = "true")
    @Requires(missingBeans = TextGenerator.class)
    public TextGenerator textGenerator(Inference4jProperties properties) {
        TextGeneratorProperties config = properties.getGenai().getTextGenerator();
        TextGenerator.Builder builder = TextGenerator.builder()
                .model(preset(TEXT_MODELS, config.getModel(), "inference4j.genai.text-generator.model"));
        if (config.getMaxLength() != null) {
            builder.maxLength(config.getMaxLength());
        }
        if (config.getMaxNewTokens() != null) {
            builder.maxNewTokens(config.getMaxNewTokens());
        }
        if (config.getTemperature() != null) {
            builder.temperature(config.getTemperature());
        }
        if (config.getTopK() != null) {
            builder.topK(config.getTopK());
        }
        if (config.getTopP() != null) {
            builder.topP(config.getTopP());
        }
        if (config.getRepetitionPenalty() != null) {
            builder.repetitionPenalty(config.getRepetitionPenalty());
        }
        if (config.getIntraOpThreads() != null) {
            builder.intraOpThreads(config.getIntraOpThreads());
        }
        return builder.build();
    }

    /**
     * Builds a {@link VisionLanguageModel} from a preset in {@link #VISION_MODELS}.
     *
     * <p>Note: preset {@link GenerativeModel} instances resolve weights through
     * {@code HuggingFaceModelSource.defaultInstance()}; to use a custom {@link ModelSource}, define your own bean.
     */
    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.genai.vision-language.enabled", value = "true")
    @Requires(missingBeans = VisionLanguageModel.class)
    public VisionLanguageModel visionLanguageModel(Inference4jProperties properties) {
        VisionLanguageProperties config = properties.getGenai().getVisionLanguage();
        VisionLanguageModel.Builder builder = VisionLanguageModel.builder()
                .model(preset(VISION_MODELS, config.getModel(), "inference4j.genai.vision-language.model"));
        if (config.getMaxLength() != null) {
            builder.maxLength(config.getMaxLength());
        }
        if (config.getTemperature() != null) {
            builder.temperature(config.getTemperature());
        }
        if (config.getTopK() != null) {
            builder.topK(config.getTopK());
        }
        if (config.getTopP() != null) {
            builder.topP(config.getTopP());
        }
        if (config.getIntraOpThreads() != null) {
            builder.intraOpThreads(config.getIntraOpThreads());
        }
        return builder.build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.genai.whisper.enabled", value = "true")
    @Requires(missingBeans = WhisperSpeechModel.class)
    public WhisperSpeechModel whisperSpeechModel(Inference4jProperties properties, ModelSource modelSource) {
        WhisperProperties config = properties.getGenai().getWhisper();
        WhisperSpeechModel.Builder builder = WhisperSpeechModel.builder()
                .modelSource(modelSource)
                .modelId(config.getModelId())
                .language(config.getLanguage())
                .task(whisperTask(config.getTask()));
        if (config.getMaxLength() != null) {
            builder.maxLength(config.getMaxLength());
        }
        if (config.getTemperature() != null) {
            builder.temperature(config.getTemperature());
        }
        if (config.getTopK() != null) {
            builder.topK(config.getTopK());
        }
        if (config.getTopP() != null) {
            builder.topP(config.getTopP());
        }
        if (config.getIntraOpThreads() != null) {
            builder.intraOpThreads(config.getIntraOpThreads());
        }
        return builder.build();
    }

    static GenerativeModel preset(Map<String, Supplier<GenerativeModel>> presets, String name, String property) {
        Supplier<GenerativeModel> preset = name != null ? presets.get(name.toLowerCase(Locale.ROOT)) : null;
        if (preset == null) {
            throw new IllegalArgumentException("Unknown " + property + " '" + name + "'. Supported: "
                    + presets.keySet().stream().sorted().toList()
                    + ". For other models, define your own bean.");
        }
        return preset.get();
    }

    static WhisperTask whisperTask(String task) {
        try {
            return WhisperTask.valueOf(task.toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException | NullPointerException ex) {
            throw new IllegalArgumentException(
                    "Unknown inference4j.genai.whisper.task '" + task + "'. Supported: [transcribe, translate]", ex);
        }
    }
}
