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
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * {@link KokoroSynthesizer} on the {@code kokoro-tts} fixture: every input token lasts 4 samples of
 * {@code (style[0] + 0.001 * id) * speed}, returned as {@code [1, samples]}. The test config frames chunks as
 * {@code [5] + ids + [6]}, allows 8 phonemes per chunk, and has voice packs of 4 rows whose first column is
 * {@code 0.01 * row} ("af_alpha") or {@code 0.5 + 0.01 * row} ("bm_beta"). Phonemes are the text itself unless a
 * test says otherwise.
 */
class KokoroSynthesizerTest {

    private static final Phonemizer IDENTITY = text -> text;
    private static final int SAMPLE_RATE = 1000;
    private static final int ROWS = 4;

    @TempDir
    Path dir;

    @BeforeEach
    void writeModel() throws IOException {
        TestModels.install(dir, "kokoro-tts", "model.onnx");
        Files.createDirectories(dir.resolve("voices"));
        writePack(dir.resolve("voices/af_alpha.bin"), 0f);
        writePack(dir.resolve("voices/bm_beta.bin"), 0.5f);
        Files.writeString(dir.resolve("config.json"), config("misaki", "len(phonemes) - 1"));
    }

    @Test
    void synthesizesOneChunkFramedByStartAndEndTokens() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            float[] samples = tts.synthesize("ab").samples();

            // ids [5, 1, 2, 6], 4 samples each; row len("ab") - 1 = 1 -> 0.01; no trims, fades or clipping
            assertThat(samples).hasSize(16);
            assertThat(samples[0]).isCloseTo(0.015f, within(1e-6f));
            assertThat(samples[4]).isCloseTo(0.011f, within(1e-6f));
            assertThat(samples[8]).isCloseTo(0.012f, within(1e-6f));
            assertThat(samples[15]).isCloseTo(0.016f, within(1e-6f));
        }
    }

    @Test
    void returnsAudioAtTheModelSampleRate() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            assertThat(tts.synthesize("ab").sampleRate()).isEqualTo(SAMPLE_RATE);
            assertThat(tts.run("ab").samples()).containsExactly(tts.synthesize("ab").samples());
        }
    }

    @Test
    void picksTheStyleRowFromThePhonemeCountIncludingUnknownSymbols() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            // "axb": 3 phonemes -> row 2, although "x" is not in the vocab and gives no id
            float[] samples = tts.synthesize("axb").samples();
            assertThat(samples).hasSize(16);
            assertThat(samples[4]).isCloseTo(0.02f + 0.001f, within(1e-6f));
            // "abcab": row 4, capped at the last row, 3
            assertThat(tts.synthesize("abcab").samples()[4]).isCloseTo(0.03f + 0.001f, within(1e-6f));
        }
    }

    @Test
    void keepsSymbolsOutsideTheVocabInTheChunkPhonemes() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("axb", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("axb");
        }
    }

    @Test
    void passesTheSpeedFromTheCallOrTheBuilder() {
        try (KokoroSynthesizer fast = kokoro().speed(2f).build()) {
            assertThat(fast.synthesize("ab").samples()[4]).isCloseTo(0.022f, within(1e-6f));
            assertThat(fast.synthesize("ab", SpeechOptions.builder().speed(1f).build()).samples()[4])
                    .isCloseTo(0.011f, within(1e-6f));
        }
    }

    @Test
    void usesTheVoiceFromTheCallOrTheBuilderByIdOrName() {
        try (KokoroSynthesizer tts = kokoro().voice("Beta").build()) {
            assertThat(tts.synthesize("ab").samples()[4]).isCloseTo(0.511f, within(1e-6f));
            assertThat(tts.synthesize("ab", SpeechOptions.builder().voice("af_alpha").build()).samples()[4])
                    .isCloseTo(0.011f, within(1e-6f));
            assertThat(tts.synthesize("ab", SpeechOptions.builder().voice("ALPHA").build()).samples()[4])
                    .isCloseTo(0.011f, within(1e-6f));
        }
    }

    @Test
    void usesTheConfigDefaultVoice() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            assertThat(tts.synthesize("ab").samples()[4]).isCloseTo(0.011f, within(1e-6f));
        }
    }

    @Test
    void doesNotClipTheWaveform() {
        try (KokoroSynthesizer tts = kokoro().voice("bm_beta").speed(3f).build()) {
            assertThat(tts.synthesize("ab").samples()[4]).isCloseTo(1.533f, within(1e-5f));
        }
    }

    @Test
    void listsTheVoicesOfTheConfigWithTheirAccent() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            assertThat(tts.voices()).containsExactly(
                    new Voice("af_alpha", "Alpha", "female, grade A", Locale.US),
                    new Voice("bm_beta", "Beta", "male, grade C", Locale.UK));
        }
    }

    @Test
    void smallerChunkLimitStreamsOneSentencePerChunk() {
        try (KokoroSynthesizer tts = kokoro().maxChunkPhonemes(4).build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab.", "ca.", "bb.");
        }
    }

    @Test
    void streamsSentencesPackedIntoChunks() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            // 11 phonemes > 8: "ab." + " ca." fit one chunk, "bb." starts the next
            assertThat(chunks).extracting(SpeechChunk::index).containsExactly(0, 1);
            assertThat(chunks).extracting(SpeechChunk::text).containsExactly("ab. ca.", "bb.");
            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab. ca.", "bb.");
            // ids [5, 2, 2, 4, 6], row 2; nothing is cut
            float[] second = chunks.get(1).audio().samples();
            assertThat(second).hasSize(20);
            assertThat(second[0]).isCloseTo(0.02f + 0.005f, within(1e-6f));
            assertThat(second[19]).isCloseTo(0.02f + 0.006f, within(1e-6f));
        }
    }

    @Test
    void joinsTheStreamedChunksWithNoSilence() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();
            tts.synthesize("ab. ca. bb.", SpeechOptions.defaults(), chunks::add);

            float[] whole = tts.synthesize("ab. ca. bb.").samples();

            float[] first = chunks.get(0).audio().samples();
            float[] second = chunks.get(1).audio().samples();
            assertThat(whole).hasSize(first.length + second.length);
            assertThat(Arrays.copyOfRange(whole, 0, first.length)).containsExactly(first);
            assertThat(Arrays.copyOfRange(whole, first.length, whole.length)).containsExactly(second);
        }
    }

    @Test
    void synthesizesEachParagraphOnItsOwn() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("ab\n\n\nca.\nb", SpeechOptions.defaults(), chunks::add);

            // fits one chunk, but line breaks cut paragraphs as Kokoro's pipeline does; indexes run across them
            assertThat(chunks).extracting(SpeechChunk::index).containsExactly(0, 1, 2);
            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("ab", "ca.", "b");
            assertThat(tts.synthesize("ab\n\n\nca.\nb").samples()).hasSize(16 + 20 + 12);
        }
    }

    @Test
    void cutsALongSentenceAtTheLastSpaceBeforeTheLimit() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("abc abcab cba", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).extracting(SpeechChunk::phonemes).containsExactly("abc", "abcab", "cba");
        }
    }

    @Test
    void returnsNoAudioForTextWithNothingToSay() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize("  \n ", SpeechOptions.defaults(), chunks::add);

            assertThat(chunks).isEmpty();
            assertThat(tts.synthesize("").samples()).isEmpty();
        }
    }

    @Test
    void rejectsAnUnknownVoice() {
        try (KokoroSynthesizer tts = kokoro().build()) {
            assertThatThrownBy(() -> tts.synthesize("ab", SpeechOptions.builder().voice("gamma").build()))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("gamma")
                    .hasMessageContaining("[af_alpha, bm_beta]");
        }
        assertThatThrownBy(() -> kokoro().voice("gamma").build())
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsAnInvalidSpeed() {
        assertThatThrownBy(() -> KokoroSynthesizer.builder().speed(0f)).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> KokoroSynthesizer.builder().speed(Float.POSITIVE_INFINITY))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void failsWhenAVoicePackIsMissing() throws IOException {
        Files.delete(dir.resolve("voices/bm_beta.bin"));

        assertThatThrownBy(() -> kokoro().build())
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("bm_beta.bin");
    }

    @Test
    void failsWhenAVoicePackHasTheWrongSize() throws IOException {
        Files.write(dir.resolve("voices/bm_beta.bin"), new byte[12]);

        assertThatThrownBy(() -> kokoro().build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("bm_beta.bin");
    }

    @Test
    void failsOnAGraphWithOtherInputs() {
        TestModels.install(dir, "silero-vad", "model.onnx");

        assertThatThrownBy(() -> kokoro().build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("input_ids");
    }

    @Test
    void failsOnAnUnknownStyleIndexRule() throws IOException {
        Files.writeString(dir.resolve("config.json"), config("misaki", "len(ids)"));

        assertThatThrownBy(() -> kokoro().build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("len(ids)");
    }

    @Test
    void asksForAPhonemizerWhenTheModelUsesAnotherAlphabet() throws IOException {
        Files.writeString(dir.resolve("config.json"), config("espeak", "len(phonemes) - 1"));

        assertThatThrownBy(() -> KokoroSynthesizer.builder().modelSource(TestModels.source(dir)).build())
                .isInstanceOf(ModelLoadException.class)
                .hasMessageContaining("espeak");
        try (KokoroSynthesizer tts = kokoro().build()) {
            assertThat(tts.synthesize("ab").samples()).hasSize(16);
        }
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
        KokoroSynthesizer tts = KokoroSynthesizer.builder().modelSource(TestModels.source(dir))
                .phonemizer(new Closeable()).build();

        tts.close();

        assertThat(closed).isFalse();
    }

    @Test
    void failsAfterClose() {
        KokoroSynthesizer tts = kokoro().build();
        tts.close();

        assertThatThrownBy(() -> tts.synthesize("ab")).isInstanceOf(IllegalStateException.class);
    }

    @Test
    void handlesCallsFromManyThreads() throws Exception {
        try (KokoroSynthesizer tts = kokoro().build()) {
            float[] expected = tts.synthesize("ab. ca. bb.\nabc").samples();
            List<Thread> threads = new ArrayList<>();
            List<float[]> results = Collections.synchronizedList(new ArrayList<>());
            for (int i = 0; i < 8; i++) {
                Thread thread = new Thread(() -> results.add(tts.synthesize("ab. ca. bb.\nabc").samples()));
                threads.add(thread);
                thread.start();
            }
            for (Thread thread : threads) {
                thread.join();
            }
            assertThat(results).hasSize(8).allSatisfy(r -> assertThat(r).containsExactly(expected));
        }
    }

    private KokoroSynthesizer.Builder kokoro() {
        return KokoroSynthesizer.builder().modelSource(TestModels.source(dir)).phonemizer(IDENTITY);
    }

    private static void writePack(Path file, float base) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(ROWS * 256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < ROWS; row++) {
            for (int column = 0; column < 256; column++) {
                buffer.putFloat(column == 0 ? base + 0.01f * row : 0f);
            }
        }
        Files.write(file, buffer.array());
    }

    private static String config(String alphabet, String styleIndex) {
        return """
                {
                  "model_type": "kokoro",
                  "version": "1.0",
                  "sample_rate": %d,
                  "phoneme_alphabet": "%s",
                  "pad_token_id": 0,
                  "start_token_id": 5,
                  "end_token_id": 6,
                  "max_phonemes": 8,
                  "style_dim": 256,
                  "style_rows": %d,
                  "style_index": "%s",
                  "default_speed": 1.0,
                  "default_voice": "af_alpha",
                  "vocab": {"$": 0, ".": 4, "a": 1, "b": 2, "c": 3, " ": 16},
                  "voices": {
                    "af_alpha": {"file": "voices/af_alpha.bin", "language": "en-us", "gender": "female",
                                 "grade": "A"},
                    "bm_beta": {"file": "voices/bm_beta.bin", "language": "en-gb", "gender": "male", "grade": "C"}
                  }
                }
                """.formatted(SAMPLE_RATE, alphabet, ROWS, styleIndex);
    }
}
