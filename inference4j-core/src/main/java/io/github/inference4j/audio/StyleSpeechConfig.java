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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Pattern;

/**
 * What differs between the speech models that {@link StyleSpeechModel} runs, read from each model's
 * {@code config.json} by its wrapper. Every model of this family takes {@code input_ids [1, T]} (int64),
 * {@code style [1, dim]} (float32, one row of the voice pack) and {@code speed [1]} (float32), and returns a
 * {@code waveform} and, for some models, the {@code durations} of each input token in frames.
 *
 * @param sampleRate          the waveform's sample rate
 * @param vocab               phoneme symbol (one code point) to token id
 * @param prefixIds           ids put before the phonemes of every chunk
 * @param suffixIds           ids put after them
 * @param filterPhonemes      whether to drop symbols outside {@code vocab} from the phonemes before chunking and
 *                            choosing the style row (Kitten); otherwise they are dropped only when mapped to ids
 *                            (Kokoro)
 * @param maxPhonemesPerChunk the most phoneme characters one model call takes
 * @param sentenceSplit       where normalized text is cut into sentences when it is too long for one chunk
 * @param styleRows           rows per voice pack
 * @param styleDim            floats per row
 * @param styleRow            which row of the voice pack a chunk uses
 * @param defaultSpeed        the speed when neither the builder nor the call sets one
 * @param post                waveform post-processing
 * @param defaultVoice        the voice id when neither the builder nor the call sets one
 * @param voices              the voices and their pack files, in the model's order
 */
record StyleSpeechConfig(int sampleRate, Map<Integer, Long> vocab, long[] prefixIds, long[] suffixIds,
                         boolean filterPhonemes, int maxPhonemesPerChunk, Pattern sentenceSplit, int styleRows,
                         int styleDim, StyleRow styleRow, float defaultSpeed, PostProcessing post,
                         String defaultVoice, List<VoiceFile> voices) {

    /**
     * This configuration with chunks capped at {@code limit} phonemes, or unchanged when {@code limit} is
     * {@code null} or not below the model's own limit.
     */
    StyleSpeechConfig withChunkLimit(Integer limit) {
        if (limit == null || limit >= maxPhonemesPerChunk) {
            return this;
        }
        return new StyleSpeechConfig(sampleRate, vocab, prefixIds, suffixIds, filterPhonemes, limit, sentenceSplit,
                styleRows, styleDim, styleRow, defaultSpeed, post, defaultVoice, voices);
    }

    StyleSpeechConfig {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(sentenceSplit, "sentenceSplit");
        Objects.requireNonNull(styleRow, "styleRow");
        Objects.requireNonNull(post, "post");
        Objects.requireNonNull(defaultVoice, "defaultVoice");
        vocab = Map.copyOf(vocab);
        voices = List.copyOf(voices);
        if (sampleRate <= 0 || maxPhonemesPerChunk <= 0 || styleRows <= 0 || styleDim <= 0) {
            throw new ModelLoadException("Invalid speech model config: sample rate " + sampleRate
                    + ", max phonemes " + maxPhonemesPerChunk + ", style " + styleRows + " x " + styleDim);
        }
        if (voices.isEmpty()) {
            throw new ModelLoadException("The speech model config lists no voices");
        }
        if (voices.stream().noneMatch(v -> v.voice().id().equals(defaultVoice))) {
            throw new ModelLoadException("The default voice '" + defaultVoice + "' is not among the model's voices");
        }
    }

    /** Which row of a voice pack styles a chunk; the index is capped at the last row. */
    enum StyleRow {
        /** {@code len(input_ids) - 1}, framing tokens included (Kitten TTS 2). */
        TOKENS_MINUS_ONE,
        /** {@code len(phonemes) - 1}, counting symbols outside the vocab too (Kokoro). */
        PHONEMES_MINUS_ONE
    }

    /**
     * Post-processing of each chunk's waveform, in this order: clip, trim the frames of the framing tokens, fade in
     * and out; then {@code gapSamples} of silence between chunks.
     *
     * @param samplesPerFrame   waveform samples per duration frame; 0 when the model has no {@code durations}
     *                          output, which disables trimming
     * @param clipMin           lower clip bound ({@link Float#NEGATIVE_INFINITY} for none)
     * @param clipMax           upper clip bound ({@link Float#POSITIVE_INFINITY} for none)
     * @param trimStartToken    cut {@code durations[0] - 1} frames from every chunk but the first
     * @param trimEndToken      cut {@code durations[last] - 1} frames from every chunk
     * @param fadeMaxSamples    longest fade; 0 for none
     * @param fadeLengthDivisor the fade is at most the chunk length divided by this
     * @param gapSamples        silence between chunks
     */
    record PostProcessing(int samplesPerFrame, float clipMin, float clipMax, boolean trimStartToken,
                          boolean trimEndToken, int fadeMaxSamples, int fadeLengthDivisor, int gapSamples) {

        PostProcessing {
            if (samplesPerFrame < 0 || fadeMaxSamples < 0 || fadeLengthDivisor <= 0 || gapSamples < 0) {
                throw new ModelLoadException("Invalid post-processing config: samples per frame "
                        + samplesPerFrame + ", fade " + fadeMaxSamples + " / " + fadeLengthDivisor + ", gap "
                        + gapSamples);
            }
        }
    }

    /**
     * A voice and its pack: raw little-endian float32, {@code styleRows x styleDim}, row-major.
     *
     * @param voice the voice
     * @param file  the pack, relative to the model directory
     */
    record VoiceFile(Voice voice, String file) {
    }

    /** The voice pack files, for the model source to fetch. */
    List<String> voiceFiles() {
        List<String> files = new ArrayList<>(voices.size());
        for (VoiceFile voice : voices) {
            files.add(voice.file());
        }
        return files;
    }

    // ---- helpers for the wrappers' config readers -------------------------------------------------------------

    /** A {@code {symbol: id}} object; every symbol must be one code point. */
    static Map<Integer, Long> vocab(JsonNode node) {
        if (node == null || !node.isObject() || node.isEmpty()) {
            throw new ModelLoadException("config.json has no vocab object");
        }
        Map<Integer, Long> vocab = new HashMap<>();
        Iterator<Map.Entry<String, JsonNode>> fields = node.fields();
        while (fields.hasNext()) {
            Map.Entry<String, JsonNode> field = fields.next();
            String symbol = field.getKey();
            if (symbol.codePointCount(0, symbol.length()) != 1 || !field.getValue().canConvertToLong()) {
                throw new ModelLoadException("Invalid vocab entry in config.json: '" + symbol + "' -> "
                        + field.getValue());
            }
            vocab.put(symbol.codePointAt(0), field.getValue().asLong());
        }
        return vocab;
    }

    /** An array of integers. */
    static long[] ids(JsonNode node, String name) {
        if (node == null || !node.isArray()) {
            throw new ModelLoadException("config.json has no " + name + " array");
        }
        long[] ids = new long[node.size()];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = node.get(i).asLong();
        }
        return ids;
    }

    /** A required field. */
    static JsonNode required(JsonNode node, String path) {
        JsonNode current = node;
        for (String part : path.split("\\.")) {
            current = current == null ? null : current.get(part);
        }
        if (current == null || current.isNull()) {
            throw new ModelLoadException("config.json has no '" + path + "'");
        }
        return current;
    }
}
