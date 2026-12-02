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

import io.github.inference4j.audio.KittenSynthesizer;
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SileroVadDetector;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.audio.Wav2Vec2Recognizer;
import io.github.inference4j.autoconfigure.Inference4jProperties.SpeechSynthesizerProperties;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Lazy;

/**
 * Auto-configuration for inference4j audio tasks.
 *
 * <p>The speech synthesizer gets its phonemizer from the context: a shared {@link EnglishPhonemizer} unless the
 * application defines its own {@link Phonemizer} bean. The synthesizer does not close an injected phonemizer; the
 * context closes it on shutdown.
 */
@AutoConfiguration
@ConditionalOnClass(Wav2Vec2Recognizer.class)
@EnableConfigurationProperties(Inference4jProperties.class)
public class Inference4jAudioAutoConfiguration {

	@Bean
	@Lazy
	@ConditionalOnMissingBean(SpeechRecognizer.class)
	@ConditionalOnProperty(prefix = "inference4j.audio.speech-recognizer", name = "enabled", havingValue = "true")
	public SpeechRecognizer speechRecognizer(Inference4jProperties properties) {
		return Wav2Vec2Recognizer.builder()
			.modelId(properties.getAudio().getSpeechRecognizer().getModelId())
			.build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(VoiceActivityDetector.class)
	@ConditionalOnProperty(prefix = "inference4j.audio.vad", name = "enabled", havingValue = "true")
	public VoiceActivityDetector voiceActivityDetector(Inference4jProperties properties) {
		return SileroVadDetector.builder()
			.modelId(properties.getAudio().getVad().getModelId())
			.build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(Phonemizer.class)
	@ConditionalOnProperty(prefix = "inference4j.audio.speech-synthesizer", name = "enabled", havingValue = "true")
	public EnglishPhonemizer englishPhonemizer() {
		return EnglishPhonemizer.builder().build();
	}

	@Bean
	@Lazy
	@ConditionalOnMissingBean(SpeechSynthesizer.class)
	@ConditionalOnProperty(prefix = "inference4j.audio.speech-synthesizer", name = "enabled", havingValue = "true")
	public SpeechSynthesizer speechSynthesizer(Inference4jProperties properties, Phonemizer phonemizer) {
		SpeechSynthesizerProperties tts = properties.getAudio().getSpeechSynthesizer();
		return switch (tts.getModel()) {
			case KITTEN -> {
				KittenSynthesizer.Builder builder = KittenSynthesizer.builder()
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
