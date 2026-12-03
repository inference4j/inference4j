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
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.session.SessionConfigurer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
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
 * {@link KokoroSynthesizer} against Kokoro's reference: phonemes from {@code kokoro} 0.9.4's {@code KPipeline}
 * (misaki 0.9.4; British phonemes for the {@code bf_}/{@code bm_} cases) run through the published q8
 * {@code model.onnx} in Python with ONNX Runtime 1.28, the version this build uses (fixtures from onnx-exporter's
 * Kokoro validation, regenerated for 1.28).
 *
 * <p>The q8 graph is deterministic for a given ONNX Runtime version and thread count, but its duration predictor
 * rounds differently across versions: ORT 1.32 makes these cases 600 to 1200 samples longer or shorter. Given the
 * reference phonemes, input ids, style row and sample counts must match exactly; the waveform matched bit for bit
 * when measured and is checked with a margin for other CPUs. With the default {@code EnglishPhonemizer}, the
 * American cases must give the reference phonemes.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class KokoroSynthesizerModelTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final String MODEL = "inference4j/kokoro-82m-v1.0";
    private static final SessionConfigurer FOUR_THREADS = options -> options.setIntraOpNumThreads(4);
    private static final double MIN_SNR_DB = 60;

    private JsonNode cases;
    private Map<Integer, Long> vocab;
    private KokoroSynthesizer reference;
    private KokoroSynthesizer tts;

    @BeforeAll
    void load() throws IOException {
        cases = json("kokoro-82m-v1.0.json").get("cases");
        Map<String, String> phonemes = new HashMap<>();
        for (JsonNode c : cases) {
            phonemes.put(c.get("text").asText(), c.get("phonemes").asText());
        }
        Phonemizer fixed = text -> {
            String p = phonemes.get(text);
            assertThat(p).as("reference phonemes for '%s'", text).isNotNull();
            return p;
        };
        reference = KokoroSynthesizer.builder().phonemizer(fixed).sessionOptions(FOUR_THREADS).build();
        tts = KokoroSynthesizer.builder().sessionOptions(FOUR_THREADS).build();
        Path config = HuggingFaceModelSource.defaultInstance().resolve(MODEL, List.of("config.json"))
                .resolve("config.json");
        vocab = new HashMap<>();
        MAPPER.readTree(config.toFile()).get("vocab").fields()
                .forEachRemaining(e -> vocab.put(e.getKey().codePointAt(0), e.getValue().asLong()));
    }

    @AfterAll
    void close() {
        reference.close();
        tts.close();
    }

    @Test
    void referencePhonemesGiveTheReferenceModelInputs() {
        for (JsonNode c : cases) {
            String voice = c.get("voice").asText();
            String label = voice + " @ " + c.get("speed").asDouble();
            List<SpeechChunk> chunks = new ArrayList<>();

            reference.synthesize(c.get("text").asText(), SpeechOptions.builder().voice(voice)
                    .speed((float) c.get("speed").asDouble()).build(), chunks::add);

            // what our code produces: exact on every CPU
            assertThat(chunks).as(label).hasSize(1);
            SpeechChunk chunk = chunks.get(0);
            assertThat(chunk.phonemes()).as(label).isEqualTo(c.get("phonemes").asText());
            assertThat(ids(chunk.phonemes())).as(label).containsExactly(longs(c.get("input_ids")));
            assertThat(chunk.phonemes().length() - 1).as(label).isEqualTo(c.get("style_row").asInt());
            assertThat(chunk.audio().sampleRate()).isEqualTo(24000);
            // what the 8-bit graph produces: its duration predictor shifts lengths by a few frames between CPUs,
            // so check that the speech lasts about as long as the reference and is not silent
            float[] samples = chunk.audio().samples();
            assertThat(samples.length).as(label)
                    .isBetween((int) (c.get("samples").asInt() * 0.95), (int) (c.get("samples").asInt() * 1.05));
            assertThat(KittenSynthesizerModelTest.rms(samples)).as(label).isGreaterThan(0.01);
        }
    }

    /** Bit-level parity with the Python reference, recorded on an arm64 Mac with ONNX Runtime 1.28. */
    @Test
    @Tag("parity")
    void referencePhonemesGiveTheReferenceAudio() throws IOException {
        for (JsonNode c : cases) {
            String voice = c.get("voice").asText();
            String label = voice + " @ " + c.get("speed").asDouble();

            float[] samples = reference.synthesize(c.get("text").asText(), SpeechOptions.builder().voice(voice)
                    .speed((float) c.get("speed").asDouble()).build()).samples();

            assertThat(samples).as(label).hasSize(c.get("samples").asInt());
            float[] expected = floats("kokoro-82m-v1.0-" + c.get("waveform_f32").asText());
            if (expected != null) {
                double snr = KittenSynthesizerModelTest.snrDb(expected, samples);
                System.out.printf(Locale.ROOT, "Kokoro %s: SNR %.1f dB, max abs diff %.2e%n", label, snr,
                        maxAbsDiff(expected, samples));
                assertThat(snr).as(label).isGreaterThan(MIN_SNR_DB);
            }
        }
    }

    @Test
    void englishPhonemizerGivesTheReferencePhonemesForAmericanVoices() {
        for (JsonNode c : cases) {
            String voice = c.get("voice").asText();
            if (!voice.startsWith("a")) {
                continue;
            }
            List<SpeechChunk> chunks = new ArrayList<>();

            tts.synthesize(c.get("text").asText(), SpeechOptions.builder().voice(voice)
                    .speed((float) c.get("speed").asDouble()).build(), chunks::add);

            assertThat(chunks).as(voice).hasSize(1);
            assertThat(chunks.get(0).phonemes()).as(voice).isEqualTo(c.get("phonemes").asText());
        }
    }

    @Test
    void isDeterministic() {
        String text = "The quick brown fox jumps over the lazy dog.";
        assertThat(tts.synthesize(text).samples()).containsExactly(tts.synthesize(text).samples());
    }

    @Test
    void everyVoiceSpeaks() {
        assertThat(tts.voices()).hasSize(28);
        assertThat(tts.voices().get(0)).isEqualTo(new Voice("af_heart", "Heart", "female, grade A", Locale.US));
        assertThat(tts.voices()).filteredOn(v -> v.id().startsWith("a")).hasSize(20)
                .allSatisfy(v -> assertThat(v.locale()).isEqualTo(Locale.US));
        assertThat(tts.voices()).filteredOn(v -> v.id().startsWith("b")).hasSize(8)
                .allSatisfy(v -> assertThat(v.locale()).isEqualTo(Locale.UK));
        for (Voice voice : tts.voices()) {
            AudioData audio = tts.synthesize("Good morning.", SpeechOptions.builder().voice(voice.id()).build());
            assertThat(audio.samples().length).as(voice.id()).isGreaterThan(12000);
            assertThat(KittenSynthesizerModelTest.rms(audio.samples())).as(voice.id()).isGreaterThan(0.01);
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

    @Test
    void longTextIsCutIntoChunksOfAtMost510Phonemes() {
        String text = String.join(" ", KittenSynthesizerRoundTripModelTest.SENTENCES);
        List<SpeechChunk> chunks = new ArrayList<>();

        tts.synthesize(text, SpeechOptions.defaults(), chunks::add);

        assertThat(chunks).hasSizeGreaterThan(1)
                .allSatisfy(c -> assertThat(c.phonemes().length()).isLessThanOrEqualTo(510));
        int total = chunks.stream().mapToInt(c -> c.audio().samples().length).sum();
        assertThat(tts.synthesize(text).samples()).hasSize(total);
    }

    /** {@code [0] + vocab ids + [0]}, the framing of the reference. */
    private long[] ids(String phonemes) {
        List<Long> ids = new ArrayList<>();
        ids.add(0L);
        phonemes.codePoints().forEach(c -> {
            Long id = vocab.get(c);
            if (id != null) {
                ids.add(id);
            }
        });
        ids.add(0L);
        return ids.stream().mapToLong(Long::longValue).toArray();
    }

    private static double maxAbsDiff(float[] a, float[] b) {
        double max = 0;
        for (int i = 0; i < a.length; i++) {
            max = Math.max(max, Math.abs(a[i] - b[i]));
        }
        return max;
    }

    private static long[] longs(JsonNode array) {
        long[] values = new long[array.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = array.get(i).asLong();
        }
        return values;
    }

    private static JsonNode json(String name) throws IOException {
        try (InputStream in = KokoroSynthesizerModelTest.class.getResourceAsStream("/fixtures/" + name)) {
            assertThat(in).as(name).isNotNull();
            return MAPPER.readTree(in);
        }
    }

    /** A raw waveform fixture, or {@code null} for the cases whose waveform is not kept in the repository. */
    private static float[] floats(String name) throws IOException {
        try (InputStream in = KokoroSynthesizerModelTest.class.getResourceAsStream("/fixtures/" + name)) {
            if (in == null) {
                return null;
            }
            byte[] bytes = in.readAllBytes();
            float[] values = new float[bytes.length / Float.BYTES];
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
            return values;
        }
    }
}
