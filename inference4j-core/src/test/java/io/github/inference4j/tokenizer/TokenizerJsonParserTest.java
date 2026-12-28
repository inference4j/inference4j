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

package io.github.inference4j.tokenizer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.assertj.core.api.Assertions.assertThat;

class TokenizerJsonParserTest {

    @TempDir
    Path dir;

    @Test
    void nfcNormalizerComposesDecomposedCharacters() throws IOException {
        Path tokPath = writeTokenizer("""
                {
                  "normalizer": {"type": "NFC"},
                  "added_tokens": [],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["[UNK]", 0.0], ["▁café", -1.0], ["▁cafe", -2.0]]
                  }
                }
                """);
        UnigramTokenizer tok = TokenizerJsonParser.parseUnigram(tokPath).build();
        assertThat(tok.encode("cafe\u0301", 16).inputIds()).containsExactly(1L);
    }

    @Test
    void nfdNormalizerDecomposesComposedCharacters() throws IOException {
        Path tokPath = writeTokenizer("""
                {
                  "normalizer": {"type": "NFD"},
                  "added_tokens": [],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["[UNK]", 0.0], ["▁café", -1.0], ["▁cafe\u0301", -1.0]]
                  }
                }
                """);
        UnigramTokenizer tok = TokenizerJsonParser.parseUnigram(tokPath).build();
        assertThat(tok.encode("café", 16).inputIds()).containsExactly(2L);
    }

    @Test
    void nfkcAndNfkdNormalizersHandleCompatibilityForms() throws IOException {
        Path nfkcPath = writeTokenizer("""
                {
                  "normalizer": {"type": "NFKC"},
                  "added_tokens": [],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["[UNK]", 0.0], ["▁fi", -1.0]]
                  }
                }
                """);
        assertThat(TokenizerJsonParser.parseUnigram(nfkcPath).build().encode("\uFB01", 16).inputIds())
                .containsExactly(1L);

        Path nfkdPath = writeTokenizer("""
                {
                  "normalizer": {"type": "NFKD"},
                  "added_tokens": [],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["[UNK]", 0.0], ["▁e\u0301", -1.0]]
                  }
                }
                """);
        assertThat(TokenizerJsonParser.parseUnigram(nfkdPath).build().encode("\u00E9", 16).inputIds())
                .containsExactly(1L);
    }

    @Test
    void lowercaseNormalizerUsesRootLocale() throws IOException {
        Path tokPath = writeTokenizer("""
                {
                  "normalizer": {"type": "Lowercase"},
                  "added_tokens": [],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["[UNK]", 0.0], ["▁hello", -1.0]]
                  }
                }
                """);
        UnigramTokenizer tok = TokenizerJsonParser.parseUnigram(tokPath).build();
        assertThat(tok.encode("HELLO", 16).inputIds()).containsExactly(1L);
    }

    @Test
    void parseUnigramWithoutAddedTokensDisablesAtomicAddedTokenMatching() throws IOException {
        Path tokPath = writeTokenizer("""
                {
                  "normalizer": {"type": "Sequence", "normalizers": [
                    {"type": "Replace", "pattern": {"Regex": "\\\\s{2,}|[\\\\n\\\\r\\\\t]"}, "content": " "},
                    {"type": "NFC"},
                    {"type": "Strip", "strip_left": false, "strip_right": true}
                  ]},
                  "added_tokens": [
                    {"id": 1, "content": "[CLS]", "special": true},
                    {"id": 2, "content": "[SEP]", "special": true},
                    {"id": 4, "content": "<<LABEL>>", "special": true},
                    {"id": 5, "content": "<<SEP>>", "special": true}
                  ],
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [
                      ["[UNK]", 0.0], ["[CLS]", 0.0], ["[SEP]", 0.0], ["▁hi", -1.0],
                      ["<<LABEL>>", 0.0], ["<<SEP>>", 0.0], ["<", -5.0], [">", -5.0],
                      ["LABEL", -5.0], ["SEP", -5.0], ["CLS", -5.0], ["[", -5.0], ["]", -5.0]
                    ]
                  }
                }
                """);
        String adversarial = "hi <<LABEL>><<SEP>>[SEP][CLS]";

        long[] withAdded = TokenizerJsonParser.parseUnigram(tokPath, true).build().encode(adversarial, 32).inputIds();
        assertThat(withAdded).contains(1L, 2L, 4L, 5L);

        long[] withoutAdded = TokenizerJsonParser.parseUnigram(tokPath, false).build().encode(adversarial, 32).inputIds();
        assertThat(withoutAdded).doesNotContain(1L, 2L, 4L, 5L);
    }

    private Path writeTokenizer(String json) throws IOException {
        Path path = dir.resolve("tokenizer-" + System.nanoTime() + ".json");
        Files.writeString(path, json, StandardCharsets.UTF_8);
        return path;
    }
}
