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
package io.github.inference4j.phonemizer;

import com.fasterxml.jackson.databind.JsonNode;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.generation.EncoderDecoderSession;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.Objects;

/**
 * English (US) phonemizer: text to phonemes in misaki's alphabet, the input of Kokoro and Kitten TTS 2.
 *
 * <p>The pipeline, as in Kitten TTS 2's espeak-free English front end:
 * <ol>
 *   <li>text normalization: numbers, dates, times, money, units and abbreviations as words;</li>
 *   <li>tokenization and part-of-speech tags for homographs ({@link PosTagger});</li>
 *   <li>misaki's lexicon rules: user entries, gold then silver lexicon, homograph readings by tag, special cases
 *       ("a", "the", "to", ...), the {@code -s}, {@code -ed} and {@code -ing} rules, acronyms, number reading;</li>
 *   <li>for words the lexicons lack: CMUdict, then a small neural G2P model (a character-level BART).</li>
 * </ol>
 *
 * <pre>{@code
 * try (EnglishPhonemizer phonemizer = EnglishPhonemizer.builder().build()) {
 *     String phonemes = phonemizer.phonemize("The meeting is at 3:45pm.");
 *     // ðə mˈiTɪŋ ɪz æt θɹˈi fˌɔɹTifˈIv pˌiˈɛm.
 * }
 * }</pre>
 *
 * <p>Model files come from {@value #DEFAULT_MODEL_ID}: the misaki lexicons ({@code us_gold.json},
 * {@code us_silver.json}), CMUdict in misaki's alphabet ({@code cmu_misaki_us.json}) and the BART G2P
 * ({@code encoder_model.onnx}, {@code decoder_model.onnx}, {@code decoder_with_past_model.onnx}, {@code config.json}).
 * With {@link Builder#neuralFallback(boolean) neuralFallback(false)} the ONNX files are not loaded, and words
 * outside the lexicons and CMUdict are left out.
 *
 * <p>The lexicon rules are ported from misaki (https://github.com/hexgrad/misaki), Apache-2.0; the normalizer and
 * the fallback from Kitten TTS (https://github.com/KittenML/KittenTTS), Apache-2.0.
 *
 * <p>Thread-safe and meant to be shared. The neural fallback runs one word at a time and remembers its answers.
 */
public final class EnglishPhonemizer implements Phonemizer, AutoCloseable {

    /** The default model: lexicons, CMUdict and the BART G2P. */
    public static final String DEFAULT_MODEL_ID = "inference4j/g2p-en-us";

    private final MisakiG2P g2p;
    private final PosTagger posTagger;
    private final boolean normalizeText;
    private final G2pBart bart;
    private final Set<String> homographs;

    private EnglishPhonemizer(MisakiG2P g2p, PosTagger posTagger, boolean normalizeText, G2pBart bart,
                              Set<String> homographs) {
        this.homographs = Set.copyOf(homographs);
        this.g2p = g2p;
        this.posTagger = posTagger;
        this.normalizeText = normalizeText;
        this.bart = bart;
    }

    /** A builder for the default model, {@value #DEFAULT_MODEL_ID}. */
    public static Builder builder() {
        return new Builder();
    }

    @Override
    public String phonemize(String text) {
        return phonemizeDetailed(text).phonemes();
    }

    /**
     * Expands numbers, dates, times, money, units and abbreviations to words, as {@link #phonemize(String)} does
     * first; with {@link Builder#normalizeText(boolean) normalizeText(false)} only strips the text.
     */
    @Override
    public String normalize(String text) {
        Objects.requireNonNull(text, "text");
        return normalizeText ? EnglishTextNormalizer.normalize(text) : text.strip();
    }

    /**
     * Phonemizes a text and returns the detail: the normalized text, and each token with its tag, phonemes and
     * where they came from.
     *
     * @param text the text
     * @return the phonemes and tokens
     */
    public PhonemizedText phonemizeDetailed(String text) {
        Objects.requireNonNull(text, "text");
        String normalized = normalize(text);
        List<EnglishTokenizer.Token> tokens = EnglishTokenizer.tokenize(normalized);
        if (tokens.isEmpty()) {
            return new PhonemizedText(normalized, "", List.of());
        }
        List<String> tags = tags(tokens);
        List<MisakiG2P.MToken> merged = g2p.phonemize(tokens, tags);
        List<PhonemizedToken> out = new ArrayList<>(merged.size());
        for (MisakiG2P.MToken tk : merged) {
            out.add(new PhonemizedToken(tk.text, tk.tag, tk.whitespace, tk.phonemes,
                    tk.phonemes == null ? null : tk.source));
        }
        return new PhonemizedText(normalized, MisakiG2P.join(merged), out);
    }

    /** The tagger's tags, sentence by sentence, with closed-class tags where it has none. */
    private List<String> tags(List<EnglishTokenizer.Token> tokens) {
        List<String> closed = EnglishTokenizer.closedClassTags(tokens);
        List<String> tags = new ArrayList<>(tokens.size());
        int start = 0;
        for (int i = 0; i < tokens.size(); i++) {
            String text = tokens.get(i).text();
            boolean sentenceEnd = text.equals(".") || text.equals("!") || text.equals("?");
            if (sentenceEnd || i == tokens.size() - 1) {
                List<String> sentence = new ArrayList<>(i + 1 - start);
                for (int j = start; j <= i; j++) {
                    sentence.add(tokens.get(j).text());
                }
                List<String> tagged = posTagger.tag(sentence);
                if (tagged == null || tagged.size() != sentence.size()) {
                    throw new InferenceException("PosTagger returned " + (tagged == null ? "null" : tagged.size()
                            + " tags") + " for " + sentence.size() + " tokens");
                }
                tags.addAll(tagged);
                start = i + 1;
            }
        }
        for (int i = 0; i < tags.size(); i++) {
            if (tags.get(i) == null) {
                tags.set(i, closed.get(i));
            }
        }
        return tags;
    }

    /**
     * The words whose reading depends on their part of speech in this phonemizer's lexicon ("record", "read",
     * "close"), lowercase. These are the words a {@link PosTagger} needs to tag.
     *
     * @return the homographs, unmodifiable
     */
    public Set<String> homographs() {
        return homographs;
    }

    @Override
    public void close() {
        if (bart != null) {
            bart.close();
        }
    }

    /** Builder for {@link EnglishPhonemizer}. */
    public static final class Builder extends AbstractModelBuilder<EnglishPhonemizer, Builder> {

        private final Map<String, String> lexicon = new LinkedHashMap<>();
        private PosTagger posTagger;
        private boolean neuralFallback = true;
        private boolean normalizeText = true;

        private Builder() {
            super(DEFAULT_MODEL_ID);
        }

        /**
         * Adds pronunciations, in misaki's alphabet, that take precedence over the lexicons
         * ({@code "inference4j" -> "ˌɪnfəɹəns fˈɔɹ ʤˈA"}). Keys are matched as written; a lowercase key also matches
         * its capitalized form.
         */
        public Builder lexicon(Map<String, String> entries) {
            Objects.requireNonNull(entries, "entries").forEach((word, phonemes) -> {
                this.lexicon.put(Objects.requireNonNull(word, "word"), Objects.requireNonNull(phonemes, "phonemes"));
            });
            return this;
        }

        /**
         * The part-of-speech tagger that chooses homograph readings. Defaults to built-in context rules for
         * homographs; {@link PosTagger#none()} reads every homograph with its default reading.
         */
        public Builder posTagger(PosTagger posTagger) {
            this.posTagger = Objects.requireNonNull(posTagger, "posTagger");
            return this;
        }

        /**
         * Whether to load the neural G2P model for words that neither the lexicons nor CMUdict hold. Defaults to
         * {@code true}; with {@code false} the ONNX files are not loaded and such words are left out (see
         * {@link PhonemizedText#unspoken()}).
         */
        public Builder neuralFallback(boolean neuralFallback) {
            this.neuralFallback = neuralFallback;
            return this;
        }

        /**
         * Whether to expand numbers, dates, times, money, units and abbreviations to words first. Defaults to
         * {@code true}; turn it off for text already in spoken form.
         */
        public Builder normalizeText(boolean normalizeText) {
            this.normalizeText = normalizeText;
            return this;
        }

        @Override
        public EnglishPhonemizer build() {
            List<String> required = new ArrayList<>(List.of(
                    "config.json", "us_gold.json", "us_silver.json", "cmu_misaki_us.json"));
            if (neuralFallback) {
                required.addAll(List.of("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"));
            }
            return load(required, this::assemble);
        }

        private EnglishPhonemizer assemble(ModelFiles files) {
            JsonNode config = files.json("config.json");
            String graphemes = requiredText(config, "grapheme_chars");
            MisakiLexicon misaki = new MisakiLexicon(golds(files.json("us_gold.json")),
                    strings(files.json("us_silver.json")), lexicon);
            Map<String, String> cmu = strings(files.json("cmu_misaki_us.json"));
            G2pBart bart = null;
            if (neuralFallback) {
                EncoderDecoderSession session = new EncoderDecoderSession(
                        files.session("encoder_model.onnx"),
                        files.session("decoder_model.onnx"),
                        files.session("decoder_with_past_model.onnx"),
                        requiredInt(config, "decoder_start_token_id"));
                bart = new G2pBart(session, graphemes, requiredText(config, "phoneme_chars"),
                        requiredInt(config, "max_position_embeddings"));
            }
            WordFallback fallback = new WordFallback(cmu, bart, graphemes.substring(4));
            PosTagger tagger = posTagger != null ? posTagger : new HeuristicPosTagger(misaki.homographs());
            return new EnglishPhonemizer(new MisakiG2P(misaki, fallback::apply), tagger, normalizeText, bart,
                    misaki.homographs());
        }

        private static Map<String, Object> golds(JsonNode root) {
            Map<String, Object> golds = new HashMap<>(root.size() * 2);
            Iterator<Map.Entry<String, JsonNode>> fields = root.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> field = fields.next();
                JsonNode value = field.getValue();
                if (value.isTextual()) {
                    golds.put(field.getKey(), value.asText());
                } else if (value.isObject()) {
                    Map<String, String> readings = new HashMap<>();
                    value.fields().forEachRemaining(r -> readings.put(r.getKey(),
                            r.getValue().isNull() ? null : r.getValue().asText()));
                    if (!readings.containsKey("DEFAULT")) {
                        throw new ModelLoadException("us_gold.json: no DEFAULT reading for " + field.getKey());
                    }
                    golds.put(field.getKey(), readings);
                }
            }
            return golds;
        }

        private static Map<String, String> strings(JsonNode root) {
            Map<String, String> map = new HashMap<>(root.size() * 2);
            root.fields().forEachRemaining(f -> {
                if (f.getValue().isTextual()) {
                    map.put(f.getKey(), f.getValue().asText());
                }
            });
            return map;
        }

        private static String requiredText(JsonNode config, String field) {
            JsonNode node = config.get(field);
            if (node == null || !node.isTextual()) {
                throw new ModelLoadException("config.json missing " + field);
            }
            return node.asText();
        }

        private static int requiredInt(JsonNode config, String field) {
            JsonNode node = config.get(field);
            if (node == null || !node.isInt()) {
                throw new ModelLoadException("config.json missing " + field);
            }
            return node.intValue();
        }
    }
}
