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

import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.preprocessing.audio.AudioLoader;
import io.github.inference4j.preprocessing.audio.AudioWriter;
import io.github.inference4j.session.SessionConfigurer;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

import static io.github.inference4j.audio.KittenSynthesizerRoundTripModelTest.LISTENING;
import static io.github.inference4j.audio.KittenSynthesizerRoundTripModelTest.PARAGRAPH;
import static io.github.inference4j.audio.KittenSynthesizerRoundTripModelTest.SENTENCES;
import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link KokoroSynthesizer} end to end: speech transcribed back with {@link MoonshineRecognizer} (word error rate on
 * the 20 Harvard sentences of the Kitten round trip), speed, and listening samples.
 *
 * <p>Environment variables:
 * <ul>
 *   <li>{@code KOKORO_PYTHON_WAVS}: a directory of {@code asr-00.wav} .. {@code asr-19.wav} from Kokoro's Python
 *       front end ({@code KPipeline} phonemes through the same q8 graph) on the same sentences, transcribed the same
 *       way for comparison;</li>
 *   <li>{@code KOKORO_LISTENING_DIR}: where to write {@code java-<voice>-<n>.wav} for the listening set.</li>
 * </ul>
 * The report is printed and written to {@code build/reports/kokoro-tts.txt}.
 */
class KokoroSynthesizerRoundTripModelTest {

    private static final SessionConfigurer FOUR_THREADS = options -> options.setIntraOpNumThreads(4);
    private static final Path REPORT = Path.of("build", "reports", "kokoro-tts.txt");
    private static final List<String> LISTENING_VOICES = List.of("af_heart", "am_michael", "bf_emma");
    private static final double MAX_WER = 0.08;

    @Test
    void roundTripThroughSpeechRecognition() throws IOException {
        StringBuilder report = new StringBuilder();
        List<AudioData> java = new ArrayList<>();
        try (KokoroSynthesizer tts = KokoroSynthesizer.builder().sessionOptions(FOUR_THREADS).build()) {
            for (String sentence : SENTENCES) {
                java.add(tts.synthesize(sentence));
            }
            speed(tts, report);
            listening(tts, report);
        }
        String pythonDir = System.getenv("KOKORO_PYTHON_WAVS");
        List<AudioData> python = new ArrayList<>();
        if (pythonDir != null) {
            for (int i = 0; i < SENTENCES.size(); i++) {
                python.add(AudioLoader.load(Path.of(pythonDir, String.format(Locale.ROOT, "asr-%02d.wav", i))));
            }
        }
        double javaWer;
        try (MoonshineRecognizer asr = MoonshineRecognizer.builder().sessionOptions(FOUR_THREADS).build()) {
            report.append("ASR round trip, MoonshineRecognizer (moonshine-streaming-small-en), voice af_heart\n");
            javaWer = wer(asr, java, "java", report);
            if (!python.isEmpty()) {
                wer(asr, python, "python", report);
            }
        }
        Files.createDirectories(REPORT.getParent());
        Files.writeString(REPORT, report.toString());
        System.out.println(report);
        assertThat(javaWer).isLessThan(MAX_WER);
    }

    @Test
    void writesListeningSamples() throws IOException {
        String dir = System.getenv("KOKORO_LISTENING_DIR");
        assumeTrue(dir != null, "KOKORO_LISTENING_DIR not set");
        try (KokoroSynthesizer tts = KokoroSynthesizer.builder().sessionOptions(FOUR_THREADS).build()) {
            for (String voice : LISTENING_VOICES) {
                for (int i = 0; i < LISTENING.size(); i++) {
                    AudioData audio = tts.synthesize(LISTENING.get(i), SpeechOptions.builder().voice(voice).build());
                    AudioWriter.write(audio, Path.of(dir, "java-" + voice + "-" + (i + 1) + ".wav"));
                }
            }
        }
    }

    private static double wer(MoonshineRecognizer asr, List<AudioData> audio, String label, StringBuilder report) {
        int errors = 0;
        int words = 0;
        for (int i = 0; i < SENTENCES.size(); i++) {
            AudioData a = audio.get(i);
            String heard = asr.transcribe(a.samples(), a.sampleRate()).text();
            int n = SENTENCES.get(i).split("\\s+").length;
            int e = (int) Math.round(WordErrorRate.of(SENTENCES.get(i), heard) * n);
            errors += e;
            words += n;
            if (e > 0) {
                report.append(String.format(Locale.ROOT, "  %s %02d: %d error(s): \"%s\"%n", label, i, e, heard));
            }
        }
        double wer = (double) errors / words;
        report.append(String.format(Locale.ROOT, "  %s WER: %d / %d words = %.2f%%%n", label, errors, words,
                100 * wer));
        return wer;
    }

    /** Real-time factor of the paragraph and the first chunk's latency, median of 5 after a warm-up. */
    private static void speed(KokoroSynthesizer tts, StringBuilder report) {
        tts.synthesize("Warm up.");
        int runs = 5;
        double[] total = new double[runs];
        double[] first = new double[runs];
        double[] shortTotal = new double[runs];
        double seconds = 0;
        double shortSeconds = 0;
        int chunks = 0;
        for (int r = 0; r < runs; r++) {
            long start = System.nanoTime();
            long[] firstAt = {0};
            List<Integer> lengths = new ArrayList<>();
            tts.synthesize(PARAGRAPH, SpeechOptions.defaults(), chunk -> {
                if (firstAt[0] == 0) {
                    firstAt[0] = System.nanoTime();
                }
                lengths.add(chunk.audio().samples().length);
            });
            long end = System.nanoTime();
            total[r] = (end - start) / 1e9;
            first[r] = (firstAt[0] - start) / 1e9;
            seconds = lengths.stream().mapToInt(Integer::intValue).sum() / 24000.0;
            chunks = lengths.size();
            start = System.nanoTime();
            shortSeconds = tts.synthesize(SENTENCES.get(0)).samples().length / 24000.0;
            shortTotal[r] = (System.nanoTime() - start) / 1e9;
        }
        double t = median(total);
        double s = median(shortTotal);
        report.append(String.format(Locale.ROOT, "Speed (4 intra-op threads, median of %d):%n", runs));
        report.append(String.format(Locale.ROOT, "  paragraph (%d chunks): %.1f s of audio in %.0f ms, RTF %.3f; "
                + "first chunk after %.0f ms%n", chunks, seconds, t * 1000, t / seconds, median(first) * 1000));
        report.append(String.format(Locale.ROOT, "  short sentence: %.1f s of audio in %.0f ms, RTF %.3f%n%n",
                shortSeconds, s * 1000, s / shortSeconds));
    }

    private static void listening(KokoroSynthesizer tts, StringBuilder report) {
        List<SpeechChunk> chunks = new ArrayList<>();
        for (String text : LISTENING) {
            tts.synthesize(text, SpeechOptions.defaults(), chunks::add);
        }
        report.append("Phonemes of the listening set:\n");
        for (SpeechChunk chunk : chunks) {
            report.append("  ").append(chunk.text()).append("\n    ").append(chunk.phonemes()).append('\n');
        }
        report.append('\n');
        report.append("Chunks of long texts (phonemes, last words):\n");
        for (String text : List.of(PARAGRAPH, String.join(" ", SENTENCES))) {
            tts.synthesize(text, SpeechOptions.defaults(), chunk -> report.append(String.format(Locale.ROOT,
                    "  %d: ...%s%n", chunk.phonemes().length(),
                    chunk.text().substring(Math.max(0, chunk.text().length() - 40)))));
        }
        report.append('\n');
    }

    private static double median(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        return sorted[sorted.length / 2];
    }
}
