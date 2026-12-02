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

import io.github.inference4j.AbstractInferenceTask;
import io.github.inference4j.InferenceSession;
import io.github.inference4j.PreprocessResult;
import io.github.inference4j.Tensor;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.model.ModelFiles;
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * The shared core of the speech synthesizers whose ONNX graph maps phoneme ids, a style vector and a speed to a
 * waveform: Kitten TTS 2 ({@link KittenSynthesizer}) and Kokoro. A wrapper reads its {@code config.json} into a
 * {@link StyleSpeechConfig}, then {@link #assemble assembles} this core and delegates every call to it.
 *
 * <p>Per call: phonemize the text, cut it into chunks ({@link #chunks}), and per chunk map phonemes to ids with the
 * framing tokens, pick the style row, run the graph and post-process the waveform ({@link ChunkTask}); chunks are
 * joined with silence. What differs between models is data in {@link StyleSpeechConfig}, not code here:
 * <ul>
 *   <li>framing tokens ({@code prefixIds}, {@code suffixIds}), the vocab, and whether unknown symbols are dropped
 *       before chunking ({@code filterPhonemes});</li>
 *   <li>the chunk limit and the sentence pattern;</li>
 *   <li>the style row rule ({@link StyleSpeechConfig.StyleRow});</li>
 *   <li>post-processing: clipping, trimming the framing tokens' frames (needs a {@code durations} output), fades
 *       and the silence between chunks ({@link StyleSpeechConfig.PostProcessing}).</li>
 * </ul>
 * A model that fits this contract needs only a wrapper class that reads its config; one that needs a new rule adds
 * a field or a {@code StyleRow} constant.
 *
 * <p>Thread-safe: the session, voice packs and config are read-only, and per-call state stays in locals.
 */
final class StyleSpeechModel implements AutoCloseable {

    static final String INPUT_IDS = "input_ids";
    static final String STYLE = "style";
    static final String SPEED = "speed";
    static final String WAVEFORM = "waveform";
    static final String DURATIONS = "durations";

    private final StyleSpeechConfig config;
    private final ChunkTask task;
    private final Map<String, float[]> packs;
    private final List<Voice> voices;
    private final Phonemizer phonemizer;
    private final AutoCloseable ownedPhonemizer;
    private final String defaultVoice;
    private final float defaultSpeed;

    private StyleSpeechModel(StyleSpeechConfig config, InferenceSession session, Map<String, float[]> packs,
                             Phonemizer phonemizer, AutoCloseable ownedPhonemizer, String defaultVoice,
                             float defaultSpeed) {
        this.config = config;
        this.task = new ChunkTask(session, config);
        this.packs = packs;
        this.phonemizer = phonemizer;
        this.ownedPhonemizer = ownedPhonemizer;
        this.defaultVoice = defaultVoice;
        this.defaultSpeed = defaultSpeed;
        List<Voice> list = new ArrayList<>(config.voices().size());
        for (StyleSpeechConfig.VoiceFile voice : config.voices()) {
            list.add(voice.voice());
        }
        this.voices = List.copyOf(list);
    }

    /**
     * Builds the core from loaded model files: opens {@code model.onnx}, checks its inputs, reads every voice pack.
     *
     * @param files              the model's files, with {@code model.onnx} and the voice packs
     * @param config             the model's config
     * @param phonemizer         the phonemizer, or {@code null} to use {@code defaultPhonemizer}
     * @param defaultPhonemizer  builds the phonemizer when none is given; the core then owns and closes it
     * @param voice              the default voice id or name, or {@code null} for the config's
     * @param speed              the default speed, or {@code null} for the config's
     * @return the core
     */
    static StyleSpeechModel assemble(ModelFiles files, StyleSpeechConfig config, Phonemizer phonemizer,
                                     Supplier<? extends Phonemizer> defaultPhonemizer,
                                     String voice, Float speed) {
        InferenceSession session = files.session("model.onnx");
        for (String input : List.of(INPUT_IDS, STYLE, SPEED)) {
            if (!session.inputNames().contains(input)) {
                throw new ModelLoadException("Expected the speech model inputs " + List.of(INPUT_IDS, STYLE, SPEED)
                        + ", got " + session.inputNames() + " (model " + files.modelId() + ")");
            }
        }
        Map<String, float[]> packs = new LinkedHashMap<>();
        for (StyleSpeechConfig.VoiceFile file : config.voices()) {
            packs.put(file.voice().id(), readPack(files.file(file.file()), config.styleRows(), config.styleDim()));
        }
        String defaultVoice = voice == null ? config.defaultVoice() : find(config.voices(), voice).voice().id();
        float defaultSpeed = speed == null ? config.defaultSpeed() : speed;
        Phonemizer resolved = phonemizer;
        AutoCloseable owned = null;
        if (resolved == null) {
            resolved = Objects.requireNonNull(defaultPhonemizer.get(), "phonemizer");
            if (resolved instanceof AutoCloseable closeable) {
                owned = files.track(closeable);
            }
        }
        return new StyleSpeechModel(config, session, Map.copyOf(packs), resolved, owned, defaultVoice,
                defaultSpeed);
    }

    List<Voice> voices() {
        return voices;
    }

    int sampleRate() {
        return config.sampleRate();
    }

    AudioData synthesize(String text, SpeechOptions options) {
        List<float[]> parts = new ArrayList<>();
        synthesize(text, options, chunk -> parts.add(chunk.audio().samples()));
        int gap = config.post().gapSamples();
        int total = 0;
        for (float[] part : parts) {
            total += part.length;
        }
        total += Math.max(0, parts.size() - 1) * gap;
        float[] out = new float[total];
        int at = 0;
        for (int i = 0; i < parts.size(); i++) {
            if (i > 0) {
                at += gap;
            }
            float[] part = parts.get(i);
            System.arraycopy(part, 0, out, at, part.length);
            at += part.length;
        }
        return new AudioData(out, config.sampleRate());
    }

    void synthesize(String text, SpeechOptions options, Consumer<SpeechChunk> listener) {
        Objects.requireNonNull(text, "text");
        Objects.requireNonNull(listener, "listener");
        SpeechOptions opts = options != null ? options : SpeechOptions.defaults();
        String voice = opts.voice() == null ? defaultVoice : find(config.voices(), opts.voice()).voice().id();
        float speed = opts.speed() == null ? defaultSpeed : opts.speed();
        float[] pack = packs.get(voice);
        List<Chunk> chunks = chunks(text);
        for (int i = 0; i < chunks.size(); i++) {
            Chunk chunk = chunks.get(i);
            float[] samples = task.run(new ChunkRequest(chunk.phonemes(), pack, speed, i == 0));
            listener.accept(new SpeechChunk(i, chunk.text(), chunk.phonemes(),
                    new AudioData(samples, config.sampleRate())));
        }
    }

    @Override
    public void close() {
        ModelFiles.closeAll(task, ownedPhonemizer);
    }

    // ---- chunking ---------------------------------------------------------------------------------------------

    /** The phonemes of one model call and the (normalized) sentences they speak. */
    record Chunk(String text, String phonemes) {
    }

    /**
     * Cuts text into chunks as Kitten TTS 2's front end does: text whose phonemes fit one chunk is one chunk;
     * otherwise the normalized text is split into sentences, each phonemized on its own, sentences too long for a
     * chunk are cut at the last space before the limit (or at the limit), and the pieces are packed greedily, joined
     * by a space.
     */
    List<Chunk> chunks(String text) {
        int max = config.maxPhonemesPerChunk();
        String whole = filter(phonemizer.phonemize(text)).strip();
        if (whole.length() <= max) {
            return whole.isEmpty() ? List.of() : List.of(new Chunk(phonemizer.normalize(text).strip(), whole));
        }
        List<Chunk> chunks = new ArrayList<>();
        StringBuilder phonemes = new StringBuilder();
        List<String> sentences = new ArrayList<>();
        for (String sentence : config.sentenceSplit().split(phonemizer.normalize(text))) {
            if (sentence.isBlank()) {
                continue;
            }
            String said = sentence.strip();
            for (String piece : wrap(filter(phonemizer.phonemize(sentence)), max)) {
                if (!phonemes.isEmpty() && phonemes.length() + 1 + piece.length() > max) {
                    chunks.add(new Chunk(String.join(" ", sentences), phonemes.toString()));
                    phonemes.setLength(0);
                    sentences.clear();
                }
                if (!phonemes.isEmpty()) {
                    phonemes.append(' ');
                }
                phonemes.append(piece);
                if (sentences.isEmpty() || !sentences.get(sentences.size() - 1).equals(said)) {
                    sentences.add(said);
                }
            }
        }
        if (!phonemes.isEmpty()) {
            chunks.add(new Chunk(String.join(" ", sentences), phonemes.toString()));
        }
        return chunks;
    }

    /** Cuts phonemes longer than {@code max} at the last space before {@code max}, or at {@code max}. */
    private static List<String> wrap(String phonemes, int max) {
        List<String> pieces = new ArrayList<>();
        String rest = phonemes.strip();
        while (rest.length() > max) {
            int cut = rest.lastIndexOf(' ', max - 1);
            cut = cut > 0 ? cut : max;
            pieces.add(rest.substring(0, cut));
            rest = rest.substring(cut).strip();
        }
        if (!rest.isEmpty()) {
            pieces.add(rest);
        }
        return pieces;
    }

    /** The phonemes without symbols outside the vocab, when the config asks for it. */
    private String filter(String phonemes) {
        if (!config.filterPhonemes()) {
            return phonemes;
        }
        StringBuilder kept = new StringBuilder(phonemes.length());
        phonemes.codePoints().filter(config.vocab()::containsKey).forEach(kept::appendCodePoint);
        return kept.toString();
    }

    // ---- voices -----------------------------------------------------------------------------------------------

    /** A voice by id, or by id or name ignoring case. */
    private static StyleSpeechConfig.VoiceFile find(List<StyleSpeechConfig.VoiceFile> voices, String voice) {
        for (StyleSpeechConfig.VoiceFile file : voices) {
            if (file.voice().id().equals(voice)) {
                return file;
            }
        }
        for (StyleSpeechConfig.VoiceFile file : voices) {
            if (file.voice().id().equalsIgnoreCase(voice) || file.voice().name().equalsIgnoreCase(voice)) {
                return file;
            }
        }
        List<String> ids = voices.stream().map(v -> v.voice().id()).toList();
        throw new IllegalArgumentException("Unknown voice '" + voice + "'; voices: " + ids);
    }

    private static float[] readPack(Path file, int rows, int dim) {
        long expected = (long) rows * dim * Float.BYTES;
        try {
            long size = Files.size(file);
            if (size != expected) {
                throw new ModelLoadException("Voice pack " + file + " has " + size + " bytes, expected " + expected
                        + " (" + rows + " x " + dim + " float32)");
            }
            float[] pack = new float[rows * dim];
            ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(pack);
            return pack;
        } catch (IOException e) {
            throw new ModelLoadException("Failed to read voice pack " + file + ": " + e.getMessage(), e);
        }
    }

    // ---- one model call ---------------------------------------------------------------------------------------

    /** One chunk to synthesize: its phonemes, the voice pack, the speed, and whether it is the first chunk. */
    record ChunkRequest(String phonemes, float[] pack, float speed, boolean first) {
    }

    /** Phonemes to framed ids and a style row, one graph run, then the waveform post-processing. */
    static final class ChunkTask extends AbstractInferenceTask<ChunkRequest, float[]> {

        ChunkTask(InferenceSession session, StyleSpeechConfig config) {
            super(session, request -> preprocess(request, config), context -> postprocess(
                    context.outputs(), context.input().first(), config.post()));
        }

        private static PreprocessResult preprocess(ChunkRequest request, StyleSpeechConfig config) {
            long[] ids = ids(request.phonemes(), config);
            int base = switch (config.styleRow()) {
                case TOKENS_MINUS_ONE -> ids.length - 1;
                case PHONEMES_MINUS_ONE -> request.phonemes().length() - 1;
            };
            int row = Math.max(0, Math.min(base, config.styleRows() - 1));
            float[] style = new float[config.styleDim()];
            System.arraycopy(request.pack(), row * config.styleDim(), style, 0, style.length);
            Map<String, Tensor> inputs = Map.of(
                    INPUT_IDS, Tensor.fromLongs(ids, new long[]{1, ids.length}),
                    STYLE, Tensor.fromFloats(style, new long[]{1, style.length}),
                    SPEED, Tensor.fromFloats(new float[]{request.speed()}, new long[]{1}));
            return PreprocessResult.of(inputs);
        }

        private static long[] ids(String phonemes, StyleSpeechConfig config) {
            long[] prefix = config.prefixIds();
            long[] suffix = config.suffixIds();
            long[] ids = new long[prefix.length + phonemes.length() + suffix.length];
            System.arraycopy(prefix, 0, ids, 0, prefix.length);
            int at = prefix.length;
            for (int i = 0; i < phonemes.length(); ) {
                int symbol = phonemes.codePointAt(i);
                Long id = config.vocab().get(symbol);
                if (id != null) {
                    ids[at++] = id;
                }
                i += Character.charCount(symbol);
            }
            System.arraycopy(suffix, 0, ids, at, suffix.length);
            at += suffix.length;
            return at == ids.length ? ids : Arrays.copyOf(ids, at);
        }

        private static float[] postprocess(Map<String, Tensor> outputs, boolean first,
                                           StyleSpeechConfig.PostProcessing post) {
            Tensor waveform = outputs.get(WAVEFORM);
            if (waveform == null) {
                throw new InferenceException("Expected a '" + WAVEFORM + "' output, got " + outputs.keySet());
            }
            float[] w = waveform.toFloats();
            for (int i = 0; i < w.length; i++) {
                w[i] = Math.max(post.clipMin(), Math.min(post.clipMax(), w[i]));
            }
            Tensor durationsTensor = outputs.get(DURATIONS);
            int frame = post.samplesPerFrame();
            if (frame > 0 && durationsTensor != null && (post.trimStartToken() || post.trimEndToken())) {
                long[] durations = durationsTensor.toLongs();
                if (durations.length > 0) {
                    long lead = first || !post.trimStartToken() ? 0 : Math.max(0, durations[0] - 1) * frame;
                    long trail = post.trimEndToken() ? Math.max(0, durations[durations.length - 1] - 1) * frame : 0;
                    if (lead + trail + frame < w.length) {
                        w = Arrays.copyOfRange(w, (int) lead, (int) (w.length - trail));
                    }
                }
            }
            int fade = Math.min(post.fadeMaxSamples(), w.length / post.fadeLengthDivisor());
            if (fade > 0) {
                float[] in = linspace(0, 1, fade);
                float[] out = linspace(1, 0, fade);
                int start = w.length - fade;
                for (int i = 0; i < fade; i++) {
                    w[i] *= in[i];
                    w[start + i] *= out[i];
                }
            }
            return w;
        }

        /** {@code numpy.linspace(start, stop, n)} cast to float32: both ends included; one point is {@code start}. */
        private static float[] linspace(double start, double stop, int n) {
            float[] ramp = new float[n];
            double step = n > 1 ? (stop - start) / (n - 1) : 0;
            for (int i = 0; i < n; i++) {
                ramp[i] = (float) (i * step + start);
            }
            if (n > 1) {
                ramp[n - 1] = (float) stop;
            }
            return ramp;
        }
    }
}
