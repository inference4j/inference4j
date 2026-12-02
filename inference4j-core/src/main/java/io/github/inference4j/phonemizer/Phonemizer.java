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

/**
 * Converts text to phonemes, the input of speech synthesis models.
 *
 * <p>Implementations are thread-safe unless they state otherwise.
 *
 * @see EnglishPhonemizer
 */
@FunctionalInterface
public interface Phonemizer {

    /**
     * Converts text to a phoneme string.
     *
     * @param text the text to convert
     * @return the phonemes, with the text's spaces and sentence punctuation kept
     */
    String phonemize(String text);

    /**
     * Rewrites text into the spoken form this phonemizer reads: numbers, dates and abbreviations as words. A speech
     * synthesizer splits long text into sentences after this step, so that abbreviation periods do not end a
     * sentence, then phonemizes each sentence on its own. Normalizing normalized text again must not change it.
     *
     * <p>The default returns the text unchanged, for phonemizers that do no normalization.
     *
     * @param text the text to normalize
     * @return the normalized text
     */
    default String normalize(String text) {
        return text;
    }
}
