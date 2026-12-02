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

package io.github.inference4j.audio;

import io.github.inference4j.TestModels;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * {@link KittenSynthesizer} on the {@code kitten-tts} fixture: {@code durations[t] = ids[t] % 3 + 1} frames of 4
 * samples, each sample {@code (style[0] + 0.001 * id) * speed}. The test config frames chunks as
 * {@code [5] + ids + [10, 5]} (5 lasts 3 frames, so the trims are visible), allows 8 phonemes per chunk, and has
 * voice packs of 8 rows whose first column is {@code 0.01 * row} ("alpha") or {@code 0.5 + 0.01 * row} ("beta").
 * Phonemes are the text itself unless a test says otherwise.
 */
class KittenSynthesizerTest {

    private static final Phonemizer IDENTITY = text -> text;
    private static final int SAMPLE_RATE = 1000;
    private static final int GAP = 5;

    @TempDir
    Path dir;

    @BeforeEach
    void writeModel() throws IOException {
        TestModels.install(dir, "kitten-tts", "model.onnx");
        Files.createDirectories(dir.resolve("voices"));
        writePack(dir.resolve("voices/alpha.bin"), 0f);
        writePack(dir.resolve("voices/beta.bin"), 0.5f);
        Files.writeString(dir.resolve("config.json"), config(SAMPLE_RATE));
    }

    @Test
    void synthesizesOneChunkWithEndTokenTrimAndFades() {
        try (KittenSynthesizer tts = kitten().build()) {
            float[] samples = tts.synthesize("ab").samples();

            // ids [5, 1, 2, 10, 5], durations [3, 2, 3, 2, 3] = 52 samples; row 4 -> 0.04; the end token's frames
            // but one are cut (8 samples), the start token's are kept on the first chunk
            assertThat(samples).hasSize(44);
            assertThat(samples[0]).isZero();
            assertThat(samples[1]).isCloseTo(0.045f, within(1e-6f));
            assertThat(samples[12]).isCloseTo(0.041f, within(1e-6f));
            assertThat(samples[20]).isCloseTo(0.042f, within(1e-6f));
            assertThat(samples[32]).isCloseTo(0.05f, within(1e-6f));
            assertThat(samples[42]).isCloseTo(0.045f, within(1e-6f));
            assertThat(samples[43]).isZero();
        }
    }

    @Test
    void returnsAudioAtTheModelSampleRate() {
        try (KittenSynthesizer tts = kitten().build()) {
            assertThat(tts.synthesize("ab").sampleRate()).isEqualTo(SAMPLE_RATE);
            assertThat(tts.run("ab").samples()).containsExactly(tts.synthesize("ab").samples());
        }
    }

    @Test
    void picksTheStyleRowFromTheTokenCount() {
        try (KittenSynthesizer tts = kitten().build()) {
            // "abc": 6 ids -> row 5
            assertThat(tts.synthesize("abc").samples()[13]).isCloseTo(0.05f + 0.001f, within(1e-6f));
            // "abcabc": 9 ids -> row 8, capped at the last row, 7
            assertThat(tts.synthesize("abcabc").samples()[13]).isCloseTo(0.07f + 0.001f, within(1e-6f));
        }
    }

    @Test
    void passesTheSpeedFromTheCallOrTheBuilder() {
        try (KittenSynthesizer fast = kitten().speed(2f).build()) {
            assertThat(fast.synthesize("ab").samples()[12]).isCloseTo(0.082f, within(1e-6f));
            assertThat(fast.synthesize("ab", SpeechOptions.builder().speed(1f).build()).samples()[12])
                    .isCloseTo(0.041f, within(1e-6f));
        }
    }

    @Test
    void usesTheVoiceFromTheCallOrTheBuilderByIdOrName() {
        try (KittenSynthesizer tts = kitten().voice("Beta").build()) {
            assertThat(tts.synthesize("ab").samples()[12]).isCloseTo(0.541f, within(1e-6f));
            assertThat(tts.synthesize("ab", SpeechOptions.builder().voice("alpha").build()).samples()[12])
                    .isCloseTo(0.041f, within(1e-6f));
            assertThat(tts.synthesize("ab", SpeechOptions.builder().voice("ALPHA").build()).samples()[12])
                    .isCloseTo(0.041f, within(1e-6f));
        }
    }

    @Test
    void clipsTheWaveform() {
        try (KittenSynthesizer tts = kitten().voice("beta").speed(3f).build()) {
            float[] samples = tts.synthesize("ab").samples();
            assertThat(samples[12]).isEqualTo(1f);
            for (float s : samples) {
                assertThat(s).isBetween(0f, 1f);
            }
        }
    }

    @Test
    void listsTheVoicesOfTheConfig() {
        try (KittenSynthesizer tts = kitten().build()) {
            assertThat(tts.voices()).containsExactly(
                    new Voice("alpha", "Alpha", "First voice (female)", Locale.US),
                    new Voice("beta", "Beta", "Second voice (male)", Locale.US));
        }
    }

    @Test
    void smallerChunkLimitStreamsOneSentencePerChunk() {
        try (KittenSynthesizer tts = kitten().maxChunkPhonemes(4).build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab.", "ca.", "bb.");
        }
    }

    @Test
    void chunkLimitAboveTheModelsChangesNothing() {
        try (KittenSynthesizer tts = kitten().maxChunkPhonemes(1000).build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab. ca.", "bb.");
        }
    }

    @Test
    void chunkLimitMustBePositive() {
        assertThatThrownBy(() -> KittenSynthesizer.builder().maxChunkPhonemes(0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("maxChunkPhonemes");
    }

    @Test
    void streamsSentencesPackedIntoChunks() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            // 11 phonemes > 8: "ab." + " ca." fit one chunk, "bb." starts the next
            assertThat(chunks).extracting(SpeechChunk::index).containsExactly(0, 1);
            assertThat(chunks).extracting(SpeechChunk::text).containsExactly("ab. ca.", "bb.");
            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab. ca.", "bb.");
            // the second chunk loses its start token's frames but one (8 samples) and its end token's (8 samples)
            // ids [5, 2, 2, 4, 10, 5] -> durations [3, 3, 3, 2, 2, 3] = 64 samples
            assertThat(chunks.get(1).audio().samples()).hasSize(64 - 8 - 8);
            assertThat(chunks.get(1).audio().samples()[2]).isCloseTo(0.05f + 0.005f, within(1e-6f));
        }
    }

    @Test
    void joinsTheStreamedChunksWithSilence() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();
            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            float[] whole = tts.synthesize("ab. ca. bb.").samples();

            float[] first = chunks.get(0).audio().samples();
            float[] second = chunks.get(1).audio().samples();
            assertThat(whole).hasSize(first.length + GAP + second.length);
            assertThat(Arrays.copyOfRange(whole, 0, first.length)).containsExactly(first);
            assertThat(Arrays.copyOfRange(whole, first.length, first.length + GAP)).containsOnly(0f);
            assertThat(Arrays.copyOfRange(whole, first.length + GAP, whole.length)).containsExactly(second);
        }
    }

    @Test
    void cutsALongSentenceAtTheLastSpaceBeforeTheLimit() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("abc abcab cba", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("abc", "abcab", "cba");
            assertThat(chunks).extracting(SpeechChunk::text).containsOnly("abc abcab cba");
        }
    }

    @Test
    void cutsAtTheLimitWhenThereIsNoSpace() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("abcabcabcab", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("abcabcab", "cab");
        }
    }

    @Test
    void splitsSentencesInTheNormalizedText() {
        Phonemizer expanding = new Phonemizer() {
            @Override
            public String phonemize(String text) {
                return normalize(text);
            }

            @Override
            public String normalize(String text) {
                // "x." stands for an abbreviation whose period does not end a sentence
                return text.replace("x.", "ab").strip();
            }
        };
        try (KittenSynthesizer tts = kitten().phonemizer(expanding).build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("x. ca. bb. cc.", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::text).containsExactly("ab ca.", "bb. cc.");
        }
    }

    @Test
    void dropsSymbolsOutsideTheVocabBeforeCounting() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("axxxxxxxxb", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab");
            assertThat(chunks.get(0).audio().samples()).hasSize(44);
        }
    }

    @Test
    void returnsNoAudioForTextWithNothingToSay() {
        try (KittenSynthesizer tts = kitten().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("  ", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).isEmpty();
            assertThat(tts.synthesize("xyz").samples()).isEmpty();
        }
    }

    @Test
    void rejectsAnUnknownVoice() {
        try (KittenSynthesizer tts = kitten().build()) {
            assertThatThrownBy(() -> tts.synthesize("ab", SpeechOptions.builder().voice("gamma").build()))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("gamma")
                    .hasMessageContaining("[alpha, beta]");
        }
        assertThatThrownBy(() -> kitten().voice("gamma").build())
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsAnInvalidSpeed() {
        assertThatThrownBy(() -> KittenSynthesizer.builder().speed(0f)).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> KittenSynthesizer.builder().speed(Float.NaN))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> SpeechOptions.builder().speed(-1f)).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new SpeechOptions(null, Float.POSITIVE_INFINITY))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void failsWhenAVoicePackIsMissing() throws IOException {
        Files.delete(dir.resolve("voices/beta.bin"));

        assertThatThrownBy(() -> kitten().build())
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("beta.bin");
    }

    @Test
    void failsWhenAVoicePackHasTheWrongSize() throws IOException {
        Files.write(dir.resolve("voices/beta.bin"), new byte[12]);

        assertThatThrownBy(() -> kitten().build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("beta.bin");
    }

    @Test
    void failsOnAGraphWithOtherInputs() {
        TestModels.install(dir, "silero-vad", "model.onnx");

        assertThatThrownBy(() -> kitten().build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("input_ids");
    }

    @Test
    void leavesAGivenPhonemizerOpen() {
        AtomicBoolean closed = new AtomicBoolean();
        class Closeable implements Phonemizer, AutoCloseable {
            @Override
            public String phonemize(String text) {
                return text;
            }

            @Override
            public void close() {
                closed.set(true);
            }
        }
        KittenSynthesizer tts = KittenSynthesizer.builder().modelSource(TestModels.source(dir))
                .phonemizer(new Closeable()).build();

        tts.close();

        assertThat(closed).isFalse();
    }

    @Test
    void failsAfterClose() {
        KittenSynthesizer tts = kitten().build();
        tts.close();

        assertThatThrownBy(() -> tts.synthesize("ab")).isInstanceOf(IllegalStateException.class);
    }

    @Test
    void handlesCallsFromManyThreads() throws Exception {
        try (KittenSynthesizer tts = kitten().build()) {
            float[] expected = tts.synthesize("ab. ca. bb.").samples();
            List<Thread> threads = new ArrayList<>();
            List<float[]> results = java.util.Collections.synchronizedList(new ArrayList<>());
            for (int i = 0; i < 8; i++) {
                Thread thread = new Thread(() -> results.add(tts.synthesize("ab. ca. bb.").samples()));
                threads.add(thread);
                thread.start();
            }
            for (Thread thread : threads) {
                thread.join();
            }
            assertThat(results).hasSize(8).allSatisfy(r -> assertThat(r).containsExactly(expected));
        }
    }

    private KittenSynthesizer.Builder kitten() {
        return KittenSynthesizer.builder().modelSource(TestModels.source(dir)).phonemizer(IDENTITY);
    }

    private static void writePack(Path file, float base) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(8 * 256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < 8; row++) {
            for (int column = 0; column < 256; column++) {
                buffer.putFloat(column == 0 ? base + 0.01f * row : 0f);
            }
        }
        Files.write(file, buffer.array());
    }

    private static String config(int sampleRate) {
        return """
                {
                  "model_type": "kitten-tts-2",
                  "language": "en",
                  "phonemizer": "misaki-en-us",
                  "sample_rate": %d,
                  "vocab": {".": 4, "a": 1, "b": 2, "c": 3, " ": 16, "…": 10},
                  "framing": {
                    "prefix_ids": [5],
                    "suffix_ids": [10, 5],
                    "unknown_symbols": "drop",
                    "max_phonemes_per_chunk": 8,
                    "sentence_split_regex": "(?<=[.!?…।])\\\\s+|(?<=[。！？])"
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
                    {"id": "alpha", "name": "Alpha", "description": "First voice (female)",
                     "file": "voices/alpha.bin"},
                    {"id": "beta", "name": "Beta", "description": "Second voice (male)", "file": "voices/beta.bin"}
                  ]
                }
                """.formatted(sampleRate);
    }
}
