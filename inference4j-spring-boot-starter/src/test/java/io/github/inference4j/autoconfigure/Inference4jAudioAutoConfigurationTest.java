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
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

import io.github.inference4j.audio.KittenSynthesizer;
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SpeechChunk;
import io.github.inference4j.audio.SpeechOptions;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.Transcription;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.audio.VoiceSegment;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;
import static org.mockito.Mockito.mock;

class Inference4jAudioAutoConfigurationTest {

	private final ApplicationContextRunner runner = new ApplicationContextRunner()
		.withConfiguration(AutoConfigurations.of(Inference4jAudioAutoConfiguration.class));

	/** Speaks phonemes as written, so the synthesizer tests need no G2P model. */
	private static final Phonemizer IDENTITY = text -> text;

	/**
	 * Seeds the model cache that the build points {@code inference4j.cache.dir} at with tiny stub synthesizers
	 * under the default Kitten and Kokoro ids, so no test downloads anything. Each stub speaks every phoneme as 4
	 * samples of {@code (style[0] + 0.001 * id) * speed}; the first style column is {@code 0.01 * row} for the first
	 * voice and {@code 0.5 + 0.01 * row} for the second. Snapshots adopted by an earlier run are removed first, so
	 * the cache always holds the stubs written here.
	 */
	@BeforeAll
	static void seedModelCache() throws IOException {
		Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
		for (String repo : List.of("inference4j--kitten-tts-2-nano-en", "inference4j--kokoro-82m-v1.0")) {
			deleteRecursively(cache.resolve("hub/models--" + repo));
		}
		Path kitten = Files.createDirectories(cache.resolve("inference4j/kitten-tts-2-nano-en/voices"))
			.getParent();
		copyStub("/kitten-stub.onnx", kitten.resolve("model.onnx"));
		writePack(kitten.resolve("voices/alpha.bin"), 8, 0f);
		writePack(kitten.resolve("voices/beta.bin"), 8, 0.5f);
		Files.writeString(kitten.resolve("config.json"), KITTEN_CONFIG);
		Path kokoro = Files.createDirectories(cache.resolve("inference4j/kokoro-82m-v1.0/voices")).getParent();
		copyStub("/kokoro-stub.onnx", kokoro.resolve("model.onnx"));
		writePack(kokoro.resolve("voices/af_alpha.bin"), 4, 0f);
		writePack(kokoro.resolve("voices/bm_beta.bin"), 4, 0.5f);
		Files.writeString(kokoro.resolve("config.json"), KOKORO_CONFIG);
	}

	@Test
	void noBeansWhenDisabled() {
		runner.run(ctx -> {
			assertThat(ctx).doesNotHaveBean(SpeechRecognizer.class);
			assertThat(ctx).doesNotHaveBean(VoiceActivityDetector.class);
			assertThat(ctx).doesNotHaveBean(SpeechSynthesizer.class);
			assertThat(ctx).doesNotHaveBean(Phonemizer.class);
		});
	}

	@Test
	void speechSynthesizerAndPhonemizerBeansAreLazy() {
		runner.withPropertyValues("inference4j.audio.speech-synthesizer.enabled=true")
			.run(ctx -> {
				assertThat(ctx).hasNotFailed();
				assertThat(ctx.getBeanFactory().getBeanDefinition("speechSynthesizer").isLazyInit()).isTrue();
				assertThat(ctx.getBeanFactory().getBeanDefinition("englishPhonemizer").isLazyInit()).isTrue();
				assertThat(ctx.getBeanNamesForType(EnglishPhonemizer.class)).containsExactly("englishPhonemizer");
			});
	}

	@Test
	void defaultSpeechSynthesizerIsKitten() {
		runner.withPropertyValues("inference4j.audio.speech-synthesizer.enabled=true")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> {
				SpeechSynthesizer tts = ctx.getBean(SpeechSynthesizer.class);
				assertThat(tts).isInstanceOf(KittenSynthesizer.class);
				// "ab" framed as [5, 1, 2, 10, 5]: style row 4 of "alpha" (0.04) plus 0.001 for id 1
				assertThat(tts.synthesize("ab").samples()[12]).isCloseTo(0.041f, within(1e-6f));
			});
	}

	@Test
	void kittenAppliesTheConfiguredVoiceSpeedAndChunkSize() {
		runner.withPropertyValues(
				"inference4j.audio.speech-synthesizer.enabled=true",
				"inference4j.audio.speech-synthesizer.voice=beta",
				"inference4j.audio.speech-synthesizer.speed=0.5",
				"inference4j.audio.speech-synthesizer.max-chunk-phonemes=4")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> {
				SpeechSynthesizer tts = ctx.getBean(SpeechSynthesizer.class);
				assertThat(tts.synthesize("ab").samples()[12]).isCloseTo(0.2705f, within(1e-6f));
				assertThat(chunks(tts, "ab. ca. bb.")).containsExactly("ab.", "ca.", "bb.");
			});
	}

	@Test
	void kokoroModelBuildsKokoroSynthesizerWithItsOwnDefaultModel() {
		runner.withPropertyValues(
				"inference4j.audio.speech-synthesizer.enabled=true",
				"inference4j.audio.speech-synthesizer.model=kokoro")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> {
				SpeechSynthesizer tts = ctx.getBean(SpeechSynthesizer.class);
				assertThat(tts).isInstanceOf(KokoroSynthesizer.class);
				// "ab" framed as [5, 1, 2, 6]: style row 1 of "af_alpha" (0.01) plus 0.001 for id 1
				assertThat(tts.synthesize("ab").samples()[4]).isCloseTo(0.011f, within(1e-6f));
			});
	}

	@Test
	void kokoroAppliesTheConfiguredVoiceSpeedAndChunkSize() {
		runner.withPropertyValues(
				"inference4j.audio.speech-synthesizer.enabled=true",
				"inference4j.audio.speech-synthesizer.model=kokoro",
				"inference4j.audio.speech-synthesizer.voice=bm_beta",
				"inference4j.audio.speech-synthesizer.speed=2",
				"inference4j.audio.speech-synthesizer.max-chunk-phonemes=4")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> {
				SpeechSynthesizer tts = ctx.getBean(SpeechSynthesizer.class);
				assertThat(tts.synthesize("ab").samples()[4]).isCloseTo(1.022f, within(1e-6f));
				assertThat(chunks(tts, "ab. ca. bb.")).containsExactly("ab.", "ca.", "bb.");
			});
	}

	@Test
	void speechSynthesizerLoadsTheConfiguredModelId() {
		runner.withPropertyValues(
				"inference4j.audio.speech-synthesizer.enabled=true",
				"inference4j.audio.speech-synthesizer.model=kokoro",
				"inference4j.audio.speech-synthesizer.model-id=acme/custom-kokoro")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> assertThatThrownBy(() -> ctx.getBean(SpeechSynthesizer.class))
				.hasStackTraceContaining("acme/custom-kokoro")
				.hasStackTraceContaining("KokoroSynthesizer$Builder"));
	}

	@Test
	void unknownVoiceFailsWhenTheBeanIsCreated() {
		runner.withPropertyValues(
				"inference4j.audio.speech-synthesizer.enabled=true",
				"inference4j.audio.speech-synthesizer.voice=nobody")
			.withBean(Phonemizer.class, () -> IDENTITY)
			.run(ctx -> assertThatThrownBy(() -> ctx.getBean(SpeechSynthesizer.class))
				.hasStackTraceContaining("nobody"));
	}

	@Test
	void userPhonemizerReplacesTheEnglishPhonemizer() {
		List<String> seen = new ArrayList<>();
		Phonemizer recording = text -> {
			seen.add(text);
			return text;
		};
		runner.withPropertyValues("inference4j.audio.speech-synthesizer.enabled=true")
			.withBean(Phonemizer.class, () -> recording)
			.run(ctx -> {
				assertThat(ctx).doesNotHaveBean(EnglishPhonemizer.class);
				ctx.getBean(SpeechSynthesizer.class).synthesize("ab");
				assertThat(seen).isNotEmpty();
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredSpeechSynthesizer() {
		SpeechSynthesizer custom = mock(SpeechSynthesizer.class);
		runner.withPropertyValues("inference4j.audio.speech-synthesizer.enabled=true")
			.withBean(SpeechSynthesizer.class, () -> custom)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(SpeechSynthesizer.class);
				assertThat(ctx).getBean(SpeechSynthesizer.class).isSameAs(custom);
			});
	}

	private static List<String> chunks(SpeechSynthesizer tts, String text) {
		List<String> phonemes = new ArrayList<>();
		tts.synthesize(text, SpeechOptions.defaults(), chunk -> phonemes.add(chunk.phonemes()));
		return phonemes;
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

	private static void copyStub(String resource, Path target) throws IOException {
		try (InputStream stub = Inference4jAudioAutoConfigurationTest.class.getResourceAsStream(resource)) {
			Files.copy(stub, target, StandardCopyOption.REPLACE_EXISTING);
		}
	}

	/** A voice pack of {@code rows} style rows of 256 floats, the first column {@code base + 0.01 * row}. */
	private static void writePack(Path file, int rows, float base) throws IOException {
		ByteBuffer buffer = ByteBuffer.allocate(rows * 256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
		for (int row = 0; row < rows; row++) {
			for (int column = 0; column < 256; column++) {
				buffer.putFloat(column == 0 ? base + 0.01f * row : 0f);
			}
		}
		Files.write(file, buffer.array());
	}

	private static final String KITTEN_CONFIG = """
			{
			  "model_type": "kitten-tts-2",
			  "language": "en",
			  "phonemizer": "misaki-en-us",
			  "sample_rate": 1000,
			  "vocab": {".": 4, "a": 1, "b": 2, "c": 3, " ": 16, "…": 10},
			  "framing": {
			    "prefix_ids": [5],
			    "suffix_ids": [10, 5],
			    "unknown_symbols": "drop",
			    "max_phonemes_per_chunk": 8,
			    "sentence_split_regex": "(?<=[.!?…])\\\\s+"
			  },
			  "style": {"rows": 8, "dim": 256},
			  "speed": {"default": 1.0},
			  "postprocessing": {
			    "samples_per_frame": 4,
			    "clip_min": -1.0,
			    "clip_max": 1.0,
			    "trim_start_token_after_first_chunk": true,
			    "trim_end_token": true,
			    "fade_max_samples": 2,
			    "fade_length_divisor": 8,
			    "chunk_gap_seconds": 0.005
			  },
			  "default_voice": "alpha",
			  "voices": [
			    {"id": "alpha", "name": "Alpha", "description": "First voice", "file": "voices/alpha.bin"},
			    {"id": "beta", "name": "Beta", "description": "Second voice", "file": "voices/beta.bin"}
			  ]
			}
			""";

	private static final String KOKORO_CONFIG = """
			{
			  "model_type": "kokoro",
			  "version": "1.0",
			  "sample_rate": 1000,
			  "phoneme_alphabet": "misaki",
			  "pad_token_id": 0,
			  "start_token_id": 5,
			  "end_token_id": 6,
			  "max_phonemes": 8,
			  "style_dim": 256,
			  "style_rows": 4,
			  "style_index": "len(phonemes) - 1",
			  "default_speed": 1.0,
			  "default_voice": "af_alpha",
			  "vocab": {"$": 0, ".": 4, "a": 1, "b": 2, "c": 3, " ": 16},
			  "voices": {
			    "af_alpha": {"file": "voices/af_alpha.bin", "language": "en-us", "gender": "female", "grade": "A"},
			    "bm_beta": {"file": "voices/bm_beta.bin", "language": "en-gb", "gender": "male", "grade": "C"}
			  }
			}
			""";

	@Test
	void noBeansWhenEnabledSetToFalse() {
		runner.withPropertyValues(
				"inference4j.audio.speech-recognizer.enabled=false",
				"inference4j.audio.vad.enabled=false")
			.run(ctx -> {
				assertThat(ctx).doesNotHaveBean(SpeechRecognizer.class);
				assertThat(ctx).doesNotHaveBean(VoiceActivityDetector.class);
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredSpeechRecognizer() {
		runner.withPropertyValues("inference4j.audio.speech-recognizer.enabled=true")
			.withUserConfiguration(CustomSpeechRecognizerConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(SpeechRecognizer.class);
				assertThat(ctx).getBean(SpeechRecognizer.class).isSameAs(CustomSpeechRecognizerConfig.INSTANCE);
			});
	}

	@Test
	void userBeanOverridesAutoConfiguredVad() {
		runner.withPropertyValues("inference4j.audio.vad.enabled=true")
			.withUserConfiguration(CustomVadConfig.class)
			.run(ctx -> {
				assertThat(ctx).hasSingleBean(VoiceActivityDetector.class);
				assertThat(ctx).getBean(VoiceActivityDetector.class).isSameAs(CustomVadConfig.INSTANCE);
			});
	}

	@Configuration(proxyBeanMethods = false)
	static class CustomSpeechRecognizerConfig {

		static final SpeechRecognizer INSTANCE = new SpeechRecognizer() {
			@Override
			public Transcription transcribe(Path audioPath) {
				return null;
			}

			@Override
			public Transcription transcribe(float[] audioData, int sampleRate) {
				return null;
			}

			@Override
			public void close() {
			}
		};

		@Bean
		SpeechRecognizer speechRecognizer() {
			return INSTANCE;
		}

	}

	@Configuration(proxyBeanMethods = false)
	static class CustomVadConfig {

		static final VoiceActivityDetector INSTANCE = new VoiceActivityDetector() {
			@Override
			public List<VoiceSegment> detect(Path audioPath) {
				return List.of();
			}

			@Override
			public List<VoiceSegment> detect(float[] audioData, int sampleRate) {
				return List.of();
			}

			@Override
			public void close() {
			}
		};

		@Bean
		VoiceActivityDetector voiceActivityDetector() {
			return INSTANCE;
		}

	}

}
