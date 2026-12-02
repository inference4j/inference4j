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
 * One token of a phonemized text.
 *
 * @param text       the token as written (after text normalization); the pieces of one written word, such as
 *                   "well-known" or "can't", form one token
 * @param tag        the part-of-speech tag used to read it, or {@code null}
 * @param whitespace the whitespace after the token, {@code " "} or {@code ""}
 * @param phonemes   the phonemes, or {@code null} when nothing could say the token
 * @param source     where the phonemes came from, or {@code null} when there are none
 */
public record PhonemizedToken(String text, String tag, String whitespace, String phonemes, PhonemeSource source) {
}
