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
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.regex.Pattern;

/**
 * Text-to-speech with <a href="https://huggingface.co/hexgrad/Kokoro-82M">Kokoro 82M</a> v1.0 (hexgrad), an
 * 82M-parameter English model that runs on CPU. Output is mono, 24 kHz.
 *
 * <pre>{@code
 * try (SpeechSynthesizer tts = KokoroSynthesizer.builder().build()) {
 *     AudioWriter.write(tts.synthesize("Marie Curie won two Nobel prizes."), Path.of("curie.wav"));
 * }
 * }</pre>
 *
 * <p>The default model, {@code inference4j/kokoro-82m-v1.0}, is the onnx-community export with 8-bit weights
 * (92 MB) and 28 English voices: 20 American ({@code af_*} female, {@code am_*} male) and 8 British ({@code bf_*},
 * {@code bm_*}). The default voice is {@code af_heart}. Weights and voices are Apache-2.0; hexgrad describes the
 * training data as permissive or non-copyrighted audio.
 *
 * <p>Text goes through an {@link EnglishPhonemizer} (US English, misaki's phoneme alphabet, the front end Kokoro
 * was trained with), built from {@code inference4j/g2p-en-us} unless {@link Builder#phonemizer(Phonemizer)}
 * supplies one. The British voices were trained on misaki's British phonemes; with the default phonemizer they speak
 * American pronunciations (rhotic "r", American vowels) in a British voice. For British pronunciation, pass a
 * phonemizer that produces misaki's British phonemes.
 *
 * <p>Synthesis follows Kokoro's reference pipeline ({@code kokoro} 0.9.4, {@code KPipeline}): text is cut into
 * paragraphs at line breaks; a paragraph longer than 510 phonemes is cut at sentence ends into chunks of at most 510
 * phonemes; each chunk is one model call, styled by row {@code len(phonemes) - 1} of the voice pack; chunks are
 * joined with no silence between them. The reference cuts long paragraphs at the last sentence end, colon or comma
 * that fits; this class cuts at sentence ends, then at spaces, so chunk boundaries can differ on paragraphs over 510
 * phonemes.
 *
 * <p>The ONNX graph is deterministic. Its output is about 3 dB louder than PyTorch Kokoro's on the same input
 * (peaks stay well below 1 on ordinary speech); the level is kept as the graph produces it.
 *
 * <p>Thread-safe and meant to be shared.
 */
public final class KokoroSynthesizer implements SpeechSynthesizer {

    private static final String DEFAULT_MODEL = "inference4j/kokoro-82m-v1.0";
    private static final String CONFIG = "config.json";
    private static final String MODEL = "model.onnx";
    private static final String MISAKI = "misaki";
    /** Where {@code KPipeline} cuts text into paragraphs, each synthesized on its own. */
    private static final Pattern PARAGRAPHS = Pattern.compile("\\n+");
    /** The first level of {@code KPipeline}'s cut points for long paragraphs. */
    private static final Pattern SENTENCES = Pattern.compile("(?<=[.!?…])\\s+");

    private final StyleSpeechModel model;

    private KokoroSynthesizer(StyleSpeechModel model) {
        this.model = model;
    }

    /** A builder for Kokoro 82M v1.0, {@code inference4j/kokoro-82m-v1.0}: 92 MB, 28 voices, voice "af_heart". */
    public static Builder builder() {
        return new Builder();
    }

    @Override
    public AudioData synthesize(String text) {
        return synthesize(text, SpeechOptions.defaults());
    }

    @Override
    public AudioData synthesize(String text, SpeechOptions options) {
        List<float[]> parts = new ArrayList<>();
        synthesize(text, options, chunk -> parts.add(chunk.audio().samples()));
        int total = 0;
        for (float[] part : parts) {
            total += part.length;
        }
        float[] samples = new float[total];
        int at = 0;
        for (float[] part : parts) {
            System.arraycopy(part, 0, samples, at, part.length);
            at += part.length;
        }
        return new AudioData(samples, model.sampleRate());
    }

    @Override
    public void synthesize(String text, SpeechOptions options, Consumer<SpeechChunk> listener) {
        Objects.requireNonNull(text, "text");
        Objects.requireNonNull(listener, "listener");
        int[] index = {0};
        String[] paragraphs = PARAGRAPHS.split(text.strip());
        for (String paragraph : paragraphs) {
            if (paragraph.isBlank() && paragraphs.length > 1) {
                continue;
            }
            model.synthesize(paragraph, options, chunk -> listener.accept(
                    new SpeechChunk(index[0]++, chunk.text(), chunk.phonemes(), chunk.audio())));
        }
    }

    @Override
    public List<Voice> voices() {
        return model.voices();
    }

    @Override
    public void close() {
        model.close();
    }

    /** Reads a Kokoro {@code config.json} (exporter layout) into the shared core's terms. */
    static StyleSpeechConfig config(JsonNode root) {
        int sampleRate = StyleSpeechConfig.required(root, "sample_rate").asInt();
        String styleIndex = root.path("style_index").asText("len(phonemes) - 1");
        if (!"len(phonemes) - 1".equals(styleIndex)) {
            throw new ModelLoadException("Unsupported style_index '" + styleIndex + "' in config.json");
        }
        List<StyleSpeechConfig.VoiceFile> voices = new ArrayList<>();
        Iterator<Map.Entry<String, JsonNode>> entries = StyleSpeechConfig.required(root, "voices").fields();
        while (entries.hasNext()) {
            Map.Entry<String, JsonNode> entry = entries.next();
            String id = entry.getKey();
            JsonNode voice = entry.getValue();
            voices.add(new StyleSpeechConfig.VoiceFile(
                    new Voice(id, name(id), description(voice), Locale.forLanguageTag(
                            voice.path("language").asText("en-us"))),
                    StyleSpeechConfig.required(voice, "file").asText()));
        }
        return new StyleSpeechConfig(
                sampleRate,
                StyleSpeechConfig.vocab(root.get("vocab")),
                new long[]{StyleSpeechConfig.required(root, "start_token_id").asLong()},
                new long[]{StyleSpeechConfig.required(root, "end_token_id").asLong()},
                false,
                StyleSpeechConfig.required(root, "max_phonemes").asInt(),
                SENTENCES,
                StyleSpeechConfig.required(root, "style_rows").asInt(),
                StyleSpeechConfig.required(root, "style_dim").asInt(),
                StyleSpeechConfig.StyleRow.PHONEMES_MINUS_ONE,
                (float) root.path("default_speed").asDouble(1.0),
                new StyleSpeechConfig.PostProcessing(0, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY,
                        false, false, 0, 1, 0),
                StyleSpeechConfig.required(root, "default_voice").asText(),
                voices);
    }

    /** {@code "af_heart"} to {@code "Heart"}. */
    private static String name(String id) {
        String name = id.substring(id.indexOf('_') + 1);
        if (name.isEmpty()) {
            return id;
        }
        return Character.toUpperCase(name.charAt(0)) + name.substring(1);
    }

    /** {@code "female, grade A"}, from the voice's gender and hexgrad's overall grade, when the config has them. */
    private static String description(JsonNode voice) {
        List<String> parts = new ArrayList<>();
        if (voice.hasNonNull("gender")) {
            parts.add(voice.get("gender").asText());
        }
        if (voice.hasNonNull("grade")) {
            parts.add("grade " + voice.get("grade").asText());
        }
        return String.join(", ", parts);
    }

    /** Builder for {@link KokoroSynthesizer}. */
    public static final class Builder extends AbstractModelBuilder<KokoroSynthesizer, Builder> {

        private String voice;
        private Float speed;
        private Phonemizer phonemizer;
        private Integer maxChunkPhonemes;

        private Builder() {
            super(DEFAULT_MODEL);
        }

        /**
         * The default voice, by id or name ({@code "af_heart"}, {@code "Heart"}); calls can override it with
         * {@link SpeechOptions#voice()}. Defaults to the model's default voice, {@code af_heart}. An unknown voice
         * fails at {@link #build()}.
         */
        public Builder voice(String voice) {
            this.voice = Objects.requireNonNull(voice, "voice");
            return this;
        }

        /**
         * The default speaking rate: 1 is normal, above 1 faster. Calls can override it with
         * {@link SpeechOptions#speed()}. Defaults to the model's default, 1.
         *
         * @throws IllegalArgumentException if {@code speed} is not a positive, finite number
         */
        public Builder speed(float speed) {
            if (!(speed > 0f && Float.isFinite(speed))) {
                throw new IllegalArgumentException("speed must be a positive number, got " + speed);
            }
            this.speed = speed;
            return this;
        }

        /**
         * The phonemizer that turns text into the model's phonemes (misaki's alphabet). Defaults to an
         * {@link EnglishPhonemizer} built from {@code inference4j/g2p-en-us} with this builder's session options,
         * which the synthesizer closes. A phonemizer given here is not closed by the synthesizer, so one
         * {@code EnglishPhonemizer} can serve several synthesizers.
         */
        public Builder phonemizer(Phonemizer phonemizer) {
            this.phonemizer = Objects.requireNonNull(phonemizer, "phonemizer");
            return this;
        }

        /**
         * Caps how many phonemes one model call speaks, so long text streams in smaller chunks: the first
         * {@link SpeechChunk} arrives sooner, at the cost of more calls and a pause at each chunk boundary.
         * Text is still cut at sentence ends first. Values at or above the model's own limit change nothing.
         * Defaults to the model's limit (510 for this model).
         *
         * @throws IllegalArgumentException if {@code phonemes} is not positive
         */
        public Builder maxChunkPhonemes(int phonemes) {
            if (phonemes < 1) {
                throw new IllegalArgumentException("maxChunkPhonemes must be positive, got " + phonemes);
            }
            this.maxChunkPhonemes = phonemes;
            return this;
        }

        @Override
        public KokoroSynthesizer build() {
            String id = resolvedModelId();
            // the voice pack files are listed in config.json, so it is fetched first
            List<String> voiceFiles = ModelFiles.load(source(), id, sessionConfigurer, List.of(CONFIG),
                    files -> config(files.json(CONFIG)).voiceFiles());
            List<String> required = new ArrayList<>(List.of(CONFIG, MODEL));
            required.addAll(voiceFiles);
            return load(id, required, files -> {
                JsonNode root = files.json(CONFIG);
                StyleSpeechConfig config = config(root).withChunkLimit(maxChunkPhonemes);
                String alphabet = root.path("phoneme_alphabet").asText(MISAKI);
                return new KokoroSynthesizer(StyleSpeechModel.assemble(files, config, phonemizer, () -> {
                    if (!MISAKI.equals(alphabet)) {
                        throw new ModelLoadException("Model " + id + " expects '" + alphabet
                                + "' phonemes; pass a matching Phonemizer with phonemizer(...)");
                    }
                    return EnglishPhonemizer.builder().sessionOptions(sessionConfigurer).build();
                }, voice, speed));
            });
        }
    }
}
