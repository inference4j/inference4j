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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Assigns part-of-speech tags to the tokens of a sentence, so that a phonemizer can choose between the readings of
 * a homograph ("to record" and "a record", "I read" in the present and in the past).
 *
 * <p>Tags are Penn Treebank tags ({@code NN}, {@code VB}, {@code VBD}, {@code VBN}, {@code JJ}, ...). A tagger may
 * return {@code null} for a token it does not tag; the phonemizer then uses its own tags for closed-class words
 * (determiners, "to", "in", numbers, punctuation) and the default reading for homographs.
 *
 * <p>Implementations must be thread-safe.
 */
@FunctionalInterface
public interface PosTagger {

    /**
     * Tags the tokens of one sentence or text.
     *
     * @param tokens the tokens, as split by the phonemizer (words, punctuation, clitics such as {@code n't})
     * @return one tag per token, {@code null} where the tagger has no tag; the same size as {@code tokens}
     */
    List<String> tag(List<String> tokens);

    /** A tagger that tags nothing: every homograph gets its default reading. */
    static PosTagger none() {
        return tokens -> new ArrayList<>(Collections.nCopies(tokens.size(), null));
    }
}
