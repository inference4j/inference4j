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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.session.SessionConfigurer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * {@link KittenSynthesizer} nano against KittenML's reference (kittenml 0.9.9 on {@code KittenML/kitten-tts-2-nano},
 * fixtures from onnx-exporter's Kitten validation and a run of {@code KittenTTS2Tiny} on a two-chunk paragraph).
 *
 * <p>The graph draws random decoder noise without a seed, so waveforms are compared with a tolerance (the reference
 * differs from itself by about 35 dB SNR across seeds); phonemes, input ids and sample counts, which follow from
 * the deterministic durations, are compared exactly.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class KittenSynthesizerModelTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String NANO = "inference4j/kitten-tts-2-nano-en";
    private static final SessionConfigurer FOUR_THREADS = options -> options.setIntraOpNumThreads(4);
    /** The reference spreads over 35.5 to 36 dB SNR between seeds. */
    private static final double MIN_SNR_DB = 30;
    private static final double MIN_ENVELOPE_CORRELATION = 0.999;
    private static final int FRAME = 600;

    private KittenSynthesizer tts;
    private Map<Integer, Long> vocab;

    @BeforeAll
    void load() throws IOException {
        tts = KittenSynthesizer.nano().sessionOptions(FOUR_THREADS).build();
        Path config = HuggingFaceModelSource.defaultInstance().resolve(NANO, List.of("config.json"))
                .resolve("config.json");
        vocab = new HashMap<>();
        MAPPER.readTree(config.toFile()).get("vocab").fields()
                .forEachRemaining(e -> vocab.put(e.getKey().codePointAt(0), e.getValue().asLong()));
    }

    @AfterAll
    void close() {
        tts.close();
    }

    @Test
    void referenceSentenceMatchesKittenMl() throws IOException {
        JsonNode reference = json("kitten-tts-2-nano-en.json");
        List<SpeechChunk> chunks = new ArrayList<>();

        tts.synthesize(reference.get("text").asText(), SpeechOptions.builder().voice("eleanor").speed(1f).build(),
                chunks::add);

        assertThat(chunks).hasSize(1);
        SpeechChunk chunk = chunks.get(0);
        assertThat(chunk.text()).isEqualTo(reference.get("normalized_text").asText());
        assertThat(chunk.phonemes()).isEqualTo(reference.get("phonemes").asText());
        assertThat(ids(chunk.phonemes())).containsExactly(longs(reference.get("input_ids")));
        float[] samples = chunk.audio().samples();
        assertThat(chunk.audio().sampleRate()).isEqualTo(24000);
        assertThat(samples).hasSize(reference.get("audio_samples").asInt());
        float[] expected = floats("kitten-tts-2-nano-en.f32");
        double snr = snrDb(expected, samples);
        double envelope = envelopeCorrelation(expected, samples);
        System.out.printf(Locale.ROOT, "Kitten nano reference sentence: SNR %.2f dB, envelope correlation %.6f%n",
                snr, envelope);
        assertThat(snr).isGreaterThan(MIN_SNR_DB);
        assertThat(envelope).isGreaterThan(MIN_ENVELOPE_CORRELATION);
    }

    @Test
    void paragraphChunksMatchKittenMl() throws IOException {
        JsonNode reference = json("kitten-tts-2-nano-en-paragraph.json");
        List<SpeechChunk> chunks = new ArrayList<>();

        tts.synthesize(reference.get("text").asText(), SpeechOptions.builder().voice("eleanor").build(),
                chunks::add);

        JsonNode expected = reference.get("chunks");
        assertThat(chunks).hasSize(expected.size());
        for (int i = 0; i < chunks.size(); i++) {
            SpeechChunk chunk = chunks.get(i);
            JsonNode want = expected.get(i);
            assertThat(chunk.index()).isEqualTo(i);
            assertThat(chunk.phonemes()).as("chunk %d", i).isEqualTo(want.get("phonemes").asText());
            long[] ids = ids(chunk.phonemes());
            assertThat(ids).as("chunk %d", i).containsExactly(longs(want.get("input_ids")));
            assertThat(Math.min(ids.length - 1, 509)).isEqualTo(want.get("style_row").asInt());
            assertThat(chunk.audio().samples()).as("chunk %d", i).hasSize(want.get("audio_samples").asInt());
            // the raw waveform is FRAME samples per duration frame; the trims cut whole frames
            long[] durations = longs(want.get("durations"));
            long trail = Math.max(0, durations[durations.length - 1] - 1) * FRAME;
            long lead = i == 0 ? 0 : Math.max(0, durations[0] - 1) * FRAME;
            assertThat(want.get("raw_samples").asLong() - lead - trail).isEqualTo(chunk.audio().samples().length);
        }
        assertThat(tts.synthesize(reference.get("text").asText()).samples())
                .hasSize(reference.get("audio_samples").asInt());
    }

    @Test
    void streamedChunksMakeUpTheOneShotAudio() throws IOException {
        String text = json("kitten-tts-2-nano-en-paragraph.json").get("text").asText();
        List<SpeechChunk> chunks = new ArrayList<>();

        tts.synthesize(text, SpeechOptions.defaults(), chunks::add);
        float[] whole = tts.synthesize(text).samples();

        int gap = (int) (0.15 * 24000);
        float[] joined = new float[whole.length];
        int at = 0;
        for (SpeechChunk chunk : chunks) {
            float[] samples = chunk.audio().samples();
            System.arraycopy(samples, 0, joined, at, samples.length);
            at += samples.length + gap;
        }
        assertThat(at - gap).isEqualTo(whole.length);
        double snr = snrDb(whole, joined);
        System.out.printf(Locale.ROOT, "Kitten nano streamed vs one-shot: SNR %.2f dB%n", snr);
        assertThat(snr).isGreaterThan(MIN_SNR_DB);
    }

    @Test
    void everyVoiceSpeaks() {
        assertThat(tts.voices()).extracting(Voice::id).containsExactly(
                "eleanor", "martha", "serena", "iris", "grace", "edith", "otis", "vincent", "max", "danny");
        assertThat(tts.voices()).allSatisfy(v -> assertThat(v.locale()).isEqualTo(Locale.US));
        for (Voice voice : tts.voices()) {
            AudioData audio = tts.synthesize("Good morning.", SpeechOptions.builder().voice(voice.id()).build());
            assertThat(audio.samples().length).as(voice.id()).isGreaterThan(12000);
            assertThat(rms(audio.samples())).as(voice.id()).isGreaterThan(0.01);
        }
    }

    @Test
    void fasterSpeedGivesShorterAudio() {
        String text = "The quick brown fox jumps over the lazy dog.";
        int normal = tts.synthesize(text).samples().length;
        int fast = tts.synthesize(text, SpeechOptions.builder().speed(1.25f).build()).samples().length;
        int slow = tts.synthesize(text, SpeechOptions.builder().speed(0.8f).build()).samples().length;
        assertThat(fast).isLessThan(normal);
        assertThat(slow).isGreaterThan(normal);
    }

    /** {@code [0] + vocab ids + [10, 0]}, the framing of the reference. */
    private long[] ids(String phonemes) {
        List<Long> ids = new ArrayList<>();
        ids.add(0L);
        phonemes.codePoints().forEach(c -> {
            Long id = vocab.get(c);
            if (id != null) {
                ids.add(id);
            }
        });
        ids.add(10L);
        ids.add(0L);
        return ids.stream().mapToLong(Long::longValue).toArray();
    }

    static double snrDb(float[] reference, float[] actual) {
        assertThat(actual).hasSameSizeAs(reference);
        double signal = 0;
        double noise = 0;
        for (int i = 0; i < reference.length; i++) {
            signal += (double) reference[i] * reference[i];
            double d = reference[i] - actual[i];
            noise += d * d;
        }
        return 10 * Math.log10(signal / Math.max(noise, 1e-20));
    }

    /** Pearson correlation of the RMS envelopes over frames of 600 samples. */
    static double envelopeCorrelation(float[] a, float[] b) {
        int frames = Math.min(a.length, b.length) / FRAME;
        double[] x = new double[frames];
        double[] y = new double[frames];
        for (int f = 0; f < frames; f++) {
            x[f] = rms(a, f * FRAME, FRAME);
            y[f] = rms(b, f * FRAME, FRAME);
        }
        double mx = 0;
        double my = 0;
        for (int f = 0; f < frames; f++) {
            mx += x[f];
            my += y[f];
        }
        mx /= frames;
        my /= frames;
        double sxy = 0;
        double sxx = 0;
        double syy = 0;
        for (int f = 0; f < frames; f++) {
            sxy += (x[f] - mx) * (y[f] - my);
            sxx += (x[f] - mx) * (x[f] - mx);
            syy += (y[f] - my) * (y[f] - my);
        }
        return sxy / Math.sqrt(sxx * syy);
    }

    static double rms(float[] samples) {
        return rms(samples, 0, samples.length);
    }

    private static double rms(float[] samples, int from, int length) {
        double sum = 0;
        for (int i = from; i < from + length; i++) {
            sum += (double) samples[i] * samples[i];
        }
        return Math.sqrt(sum / Math.max(1, length));
    }

    private static long[] longs(JsonNode array) {
        long[] values = new long[array.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = array.get(i).asLong();
        }
        return values;
    }

    private static JsonNode json(String name) throws IOException {
        try (InputStream in = KittenSynthesizerModelTest.class.getResourceAsStream("/fixtures/" + name)) {
            assertThat(in).as(name).isNotNull();
            return MAPPER.readTree(in);
        }
    }

    private static float[] floats(String name) throws IOException {
        try (InputStream in = KittenSynthesizerModelTest.class.getResourceAsStream("/fixtures/" + name)) {
            assertThat(in).as(name).isNotNull();
            byte[] bytes = in.readAllBytes();
            float[] values = new float[bytes.length / Float.BYTES];
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
            return values;
        }
    }
}
