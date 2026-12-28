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

import java.util.Map;

import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.genai.audio.WhisperSpeechModel;
import io.github.inference4j.genai.audio.WhisperTask;
import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class Inference4jGenaiFactoryTest {

    @Test
    void noBeansWhenDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.containsBean(TextGenerator.class)).isFalse();
            assertThat(ctx.containsBean(VisionLanguageModel.class)).isFalse();
            assertThat(ctx.containsBean(WhisperSpeechModel.class)).isFalse();
        }
    }

    @Test
    void whisperReplacesWav2Vec2WhenBothAreEnabled() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.audio.speech-recognizer.enabled", true,
                "inference4j.genai.whisper.enabled", true))) {
            assertThat(ctx.getActiveBeanRegistrations(WhisperSpeechModel.class)).isEmpty();
            var definitions = ctx.getBeanDefinitions(SpeechRecognizer.class);
            assertThat(definitions).hasSize(1);
            assertThat(definitions.iterator().next().getBeanType()).isEqualTo(WhisperSpeechModel.class);
        }
    }

    @Test
    void keepsWav2Vec2WhenWhisperIsDisabledOrAbsentFromClasspath() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.audio.speech-recognizer.enabled", true,
                "inference4j.genai.whisper.enabled", false))) {
            var definitions = ctx.getBeanDefinitions(SpeechRecognizer.class);
            assertThat(definitions).hasSize(1);
            var definition = definitions.iterator().next();
            assertThat(definition.getBeanType()).isEqualTo(SpeechRecognizer.class);
            assertThat(definition.getDeclaringType()).contains(Inference4jAudioFactory.class);
            assertThat(ctx.getBeanDefinitions(WhisperSpeechModel.class)).isEmpty();
        }

        ClassLoader hidingWhisper = new ClassLoader(getClass().getClassLoader()) {
            @Override
            protected Class<?> loadClass(String name, boolean resolve) throws ClassNotFoundException {
                if ("io.github.inference4j.genai.audio.WhisperSpeechModel".equals(name)) {
                    throw new ClassNotFoundException(name);
                }
                return super.loadClass(name, resolve);
            }
        };
        try (ApplicationContext ctx = ApplicationContext.builder()
                .classLoader(hidingWhisper)
                .properties(Map.of(
                        "inference4j.audio.speech-recognizer.enabled", true,
                        "inference4j.genai.whisper.enabled", true))
                .start()) {
            assertThat(NotOverriddenByWhisperCondition.isOverriddenByWhisper(ctx)).isFalse();
        }
    }

    @Test
    void validatesPresetsAndWhisperTask() {
        assertThat(Inference4jGenaiFactory.preset(
                Inference4jGenaiFactory.TEXT_MODELS, "PHI-3-MINI", "inference4j.genai.text-generator.model"))
                .isNotNull();
        assertThatThrownBy(() -> Inference4jGenaiFactory.preset(
                Inference4jGenaiFactory.TEXT_MODELS, "unknown-llm", "inference4j.genai.text-generator.model"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("unknown-llm")
                .hasMessageContaining("phi-3-mini");

        assertThat(Inference4jGenaiFactory.preset(
                Inference4jGenaiFactory.VISION_MODELS, "PHI-3.5-VISION", "inference4j.genai.vision-language.model"))
                .isNotNull();
        assertThatThrownBy(() -> Inference4jGenaiFactory.preset(
                Inference4jGenaiFactory.VISION_MODELS, "unknown-vlm", "inference4j.genai.vision-language.model"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("unknown-vlm")
                .hasMessageContaining("qwen3-vl-2b");

        assertThat(Inference4jGenaiFactory.whisperTask("transcribe")).isEqualTo(WhisperTask.TRANSCRIBE);
        assertThat(Inference4jGenaiFactory.whisperTask("TRANSLATE")).isEqualTo(WhisperTask.TRANSLATE);
        assertThatThrownBy(() -> Inference4jGenaiFactory.whisperTask("summarize"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("transcribe, translate");
    }
}
