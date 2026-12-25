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

import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.preprocessing.audio.AudioData;
import tools.jackson.databind.JsonNode;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.regex.Pattern;

/**
 * Text-to-speech with <a href="https://github.com/KittenML/KittenTTS">Kitten TTS 2</a> (KittenML), small English
 * models that run on CPU. Output is mono, 24 kHz.
 *
 * <pre>{@code
 * try (SpeechSynthesizer tts = KittenSynthesizer.builder().build()) {
 *     AudioWriter.write(tts.synthesize("Marie Curie won two Nobel prizes."), Path.of("curie.wav"));
 * }
 * }</pre>
 *
 * <p>Presets:
 * <ul>
 *   <li>{@link #nano()} (default): {@code inference4j/kitten-tts-2-nano-en}, 17 MB (int8 weights), 10 voices.</li>
 * </ul>
 * Model weights, voices and the English G2P files are Apache-2.0. KittenML does not state the training data of
 * these models.
 *
 * <p>Text goes through an {@link EnglishPhonemizer} (US English, misaki's phoneme alphabet, the front end the
 * models were trained with), built from {@code inference4j/g2p-en-us} unless {@link Builder#phonemizer(Phonemizer)}
 * supplies one. Text longer than 350 phonemes is cut at sentence ends into chunks of at most 350 phonemes; each
 * chunk is one model call. Synthesis follows KittenML's reference: the waveform is clipped to [-1, 1], the frames of
 * the end token (and of the start token, after the first chunk) are cut, each chunk fades in and out over 5 ms, and
 * chunks are joined with 0.15 s of silence.
 *
 * <p>The model adds random noise in its decoder, so the same text gives slightly different audio on every call.
 *
 * <p>Thread-safe and meant to be shared.
 */
public final class KittenSynthesizer implements SpeechSynthesizer {

    private static final String NANO = "inference4j/kitten-tts-2-nano-en";
    private static final String CONFIG = "config.json";
    private static final String MODEL = "model.onnx";
    private static final String ENGLISH_PHONEMIZER = "misaki-en-us";

    private final StyleSpeechModel model;

    private KittenSynthesizer(StyleSpeechModel model) {
        this.model = model;
    }

    /** Kitten TTS 2 nano, English: 17 MB, 10 voices, default voice "eleanor". The default. */
    public static Builder nano() {
        return new Builder().modelId(NANO);
    }

    /** A builder for the default model, {@link #nano()}. */
    public static Builder builder() {
        return nano();
    }

    @Override
    public AudioData synthesize(String text) {
        return model.synthesize(text, SpeechOptions.defaults());
    }

    @Override
    public AudioData synthesize(String text, SpeechOptions options) {
        return model.synthesize(text, options);
    }

    @Override
    public void synthesize(String text, SpeechOptions options, Consumer<SpeechChunk> listener) {
        model.synthesize(text, options, listener);
    }

    @Override
    public List<Voice> voices() {
        return model.voices();
    }

    @Override
    public void close() {
        model.close();
    }

    /** Reads a Kitten TTS 2 {@code config.json} (exporter layout) into the shared core's terms. */
    static StyleSpeechConfig config(JsonNode root) {
        JsonNode framing = StyleSpeechConfig.required(root, "framing");
        JsonNode post = StyleSpeechConfig.required(root, "postprocessing");
        int sampleRate = StyleSpeechConfig.required(root, "sample_rate").asInt();
        Locale locale = locale(root);
        List<StyleSpeechConfig.VoiceFile> voices = new ArrayList<>();
        for (JsonNode voice : StyleSpeechConfig.required(root, "voices")) {
            String id = StyleSpeechConfig.required(voice, "id").asString();
            voices.add(new StyleSpeechConfig.VoiceFile(
                    new Voice(id, voice.path("name").asString(id), voice.path("description").asString(""), locale),
                StyleSpeechConfig.required(voice, "file").asString()));
        }
        boolean drop = "drop".equals(framing.path("unknown_symbols").asString("drop"));
        return new StyleSpeechConfig(
                sampleRate,
                StyleSpeechConfig.vocab(root.get("vocab")),
                StyleSpeechConfig.ids(framing.get("prefix_ids"), "framing.prefix_ids"),
                StyleSpeechConfig.ids(framing.get("suffix_ids"), "framing.suffix_ids"),
                drop,
                StyleSpeechConfig.required(framing, "max_phonemes_per_chunk").asInt(),
                Pattern.compile(StyleSpeechConfig.required(framing, "sentence_split_regex").asString()),
                StyleSpeechConfig.required(root, "style.rows").asInt(),
                StyleSpeechConfig.required(root, "style.dim").asInt(),
                StyleSpeechConfig.StyleRow.TOKENS_MINUS_ONE,
                (float) root.path("speed").path("default").asDouble(1.0),
                new StyleSpeechConfig.PostProcessing(
                        StyleSpeechConfig.required(post, "samples_per_frame").asInt(),
                        (float) post.path("clip_min").asDouble(Float.NEGATIVE_INFINITY),
                        (float) post.path("clip_max").asDouble(Float.POSITIVE_INFINITY),
                        post.path("trim_start_token_after_first_chunk").asBoolean(false),
                        post.path("trim_end_token").asBoolean(false),
                        post.path("fade_max_samples").asInt(0),
                        post.path("fade_length_divisor").asInt(1),
                        (int) (post.path("chunk_gap_seconds").asDouble(0) * sampleRate)),
            StyleSpeechConfig.required(root, "default_voice").asString(),
                voices);
    }

    /** {@code en-US} for the misaki US phonemizer, otherwise the config's language. */
    private static Locale locale(JsonNode root) {
        String phonemizer = root.path("phonemizer").asString("");
        if (phonemizer.startsWith("misaki-")) {
            return Locale.forLanguageTag(phonemizer.substring("misaki-".length()));
        }
        return Locale.forLanguageTag(root.path("language").asString("en"));
    }

    /** Builder for {@link KittenSynthesizer}. */
    public static final class Builder extends AbstractModelBuilder<KittenSynthesizer, Builder> {

        private String voice;
        private Float speed;
        private Phonemizer phonemizer;
        private Integer maxChunkPhonemes;

        private Builder() {
            super(NANO);
        }

        /**
         * The default voice, by id or name ({@code "eleanor"}, {@code "Martha"}); calls can override it with
         * {@link SpeechOptions#voice()}. Defaults to the model's default voice. An unknown voice fails at
         * {@link #build()}.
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
         * Defaults to the model's limit (350 for this model).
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
        public KittenSynthesizer build() {
            String id = resolvedModelId();
            // the voice pack files are listed in config.json, so it is fetched first
            List<String> voiceFiles = ModelFiles.load(source(), id, sessionConfigurer, List.of(CONFIG),
                    files -> config(files.json(CONFIG)).voiceFiles());
            List<String> required = new ArrayList<>(List.of(CONFIG, MODEL));
            required.addAll(voiceFiles);
            return load(id, required, files -> {
                JsonNode root = files.json(CONFIG);
                StyleSpeechConfig config = config(root).withChunkLimit(maxChunkPhonemes);
                String phonemes = root.path("phonemizer").asString(ENGLISH_PHONEMIZER);
                return new KittenSynthesizer(StyleSpeechModel.assemble(files, config, phonemizer, () -> {
                    if (!ENGLISH_PHONEMIZER.equals(phonemes)) {
                        throw new ModelLoadException("Model " + id + " expects '" + phonemes
                                + "' phonemes; pass a matching Phonemizer with phonemizer(...)");
                    }
                    return EnglishPhonemizer.builder().sessionOptions(sessionConfigurer).build();
                }, voice, speed));
            });
        }
    }
}
