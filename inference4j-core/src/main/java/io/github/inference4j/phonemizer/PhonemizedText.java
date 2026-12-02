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

import java.util.List;

/**
 * A text and its phonemes, with the token-by-token detail.
 *
 * @param text     the text that was phonemized, after normalization ("$5" as "five dollars")
 * @param phonemes the phoneme string
 * @param tokens   the tokens, in order
 */
public record PhonemizedText(String text, String phonemes, List<PhonemizedToken> tokens) {

    public PhonemizedText {
        tokens = List.copyOf(tokens);
    }

    /** The tokens nothing could say (no lexicon entry, no dictionary entry, no neural fallback). */
    public List<String> unspoken() {
        return tokens.stream().filter(t -> t.phonemes() == null).map(PhonemizedToken::text).toList();
    }
}
