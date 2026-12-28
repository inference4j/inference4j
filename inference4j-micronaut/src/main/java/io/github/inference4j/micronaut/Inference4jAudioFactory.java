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

import io.github.inference4j.audio.KittenSynthesizer;
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SileroVadDetector;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.audio.Wav2Vec2Recognizer;
import io.github.inference4j.micronaut.Inference4jProperties.SpeechSynthesizerProperties;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for inference4j audio tasks.
 *
 * <p>The speech synthesizer injects its {@link Phonemizer} from the context: a shared {@link EnglishPhonemizer}
 * unless the application defines its own {@link Phonemizer} bean. When {@code inference4j.genai.whisper.enabled=true}
 * and {@code inference4j-genai} is on the classpath, {@code Wav2Vec2Recognizer} backs off to {@code WhisperSpeechModel}.
 */
@Factory
@Requires(classes = Wav2Vec2Recognizer.class)
public class Inference4jAudioFactory {

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.audio.speech-recognizer.enabled", value = "true")
    @Requires(condition = NotOverriddenByWhisperCondition.class)
    @Requires(missingBeans = SpeechRecognizer.class)
    public SpeechRecognizer speechRecognizer(Inference4jProperties properties, ModelSource modelSource) {
        return Wav2Vec2Recognizer.builder()
                .modelSource(modelSource)
                .modelId(properties.getAudio().getSpeechRecognizer().getModelId())
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.audio.vad.enabled", value = "true")
    @Requires(missingBeans = VoiceActivityDetector.class)
    public VoiceActivityDetector voiceActivityDetector(Inference4jProperties properties, ModelSource modelSource) {
        return SileroVadDetector.builder()
                .modelSource(modelSource)
                .modelId(properties.getAudio().getVad().getModelId())
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.audio.speech-synthesizer.enabled", value = "true")
    @Requires(missingBeans = Phonemizer.class)
    public EnglishPhonemizer englishPhonemizer(ModelSource modelSource) {
        return EnglishPhonemizer.builder()
                .modelSource(modelSource)
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.audio.speech-synthesizer.enabled", value = "true")
    @Requires(missingBeans = SpeechSynthesizer.class)
    public SpeechSynthesizer speechSynthesizer(
            Inference4jProperties properties,
            ModelSource modelSource,
            Phonemizer phonemizer) {
        SpeechSynthesizerProperties tts = properties.getAudio().getSpeechSynthesizer();
        return switch (tts.getModel()) {
            case KITTEN -> {
                KittenSynthesizer.Builder builder = KittenSynthesizer.builder()
                        .modelSource(modelSource)
                        .modelId(tts.getModelId())
                        .phonemizer(phonemizer);
                if (tts.getVoice() != null) {
                    builder.voice(tts.getVoice());
                }
                if (tts.getSpeed() != null) {
                    builder.speed(tts.getSpeed());
                }
                if (tts.getMaxChunkPhonemes() != null) {
                    builder.maxChunkPhonemes(tts.getMaxChunkPhonemes());
                }
                yield builder.build();
            }
            case KOKORO -> {
                KokoroSynthesizer.Builder builder = KokoroSynthesizer.builder()
                        .modelSource(modelSource)
                        .modelId(tts.getModelId())
                        .phonemizer(phonemizer);
                if (tts.getVoice() != null) {
                    builder.voice(tts.getVoice());
                }
                if (tts.getSpeed() != null) {
                    builder.speed(tts.getSpeed());
                }
                if (tts.getMaxChunkPhonemes() != null) {
                    builder.maxChunkPhonemes(tts.getMaxChunkPhonemes());
                }
                yield builder.build();
            }
        };
    }
}
