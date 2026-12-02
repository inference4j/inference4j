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
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Parity of {@link EnglishPhonemizer} with Kitten TTS 2's English front end (misaki 0.9.4 with spaCy
 * {@code en_core_web_sm} tags, CMUdict, the BART G2P), on the reference fixtures from onnx-exporter's
 * {@code validation/g2p_en_us_fixtures.py}: the 720 Harvard sentences and 103 lines of numbers, dates, names and
 * abbreviations. Also homograph accuracy on the #258 sentence set, with no tags and with the default tagger.
 *
 * <p>Three runs per set: the default phonemizer; one fed the reference's spaCy tags, which measures the port alone;
 * and one with {@link PosTagger#none()}. The report is printed and written to
 * {@code build/reports/phonemizer-parity.txt}.
 */
class EnglishPhonemizerModelTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final Path REPORT = Path.of("build", "reports", "phonemizer-parity.txt");

    private static EnglishPhonemizer defaultPhonemizer;
    private static EnglishPhonemizer untagged;
    private static EnglishPhonemizer referenceTagged;
    private static final ReferenceTagger REFERENCE_TAGGER = new ReferenceTagger();
    private static final StringBuilder REPORT_TEXT = new StringBuilder();

    @BeforeAll
    static void load() {
        long start = System.nanoTime();
        defaultPhonemizer = EnglishPhonemizer.builder().build();
        REPORT_TEXT.append(String.format(Locale.ROOT, "Load time (lexicons, CMUdict, BART): %.0f ms%n%n",
                (System.nanoTime() - start) / 1e6));
        untagged = EnglishPhonemizer.builder().posTagger(PosTagger.none()).build();
        referenceTagged = EnglishPhonemizer.builder().posTagger(REFERENCE_TAGGER).build();
    }

    @AfterAll
    static void close() throws IOException {
        defaultPhonemizer.close();
        untagged.close();
        referenceTagged.close();
        Files.createDirectories(REPORT.getParent());
        Files.writeString(REPORT, REPORT_TEXT.toString());
        System.out.println(REPORT_TEXT);
    }

    @Test
    void harvardSentencesMatchTheReference() throws IOException {
        JsonNode entries = fixture("g2p-en-us-harvard.json").get("entries");

        long start = System.nanoTime();
        Parity withDefaultTagger = measure(entries, defaultPhonemizer, false);
        double millisPerSentence = (System.nanoTime() - start) / 1e6 / entries.size();
        Parity withReferenceTags = measure(entries, referenceTagged, true);
        Parity withoutTags = measure(entries, untagged, false);
        report("Harvard sentences (" + entries.size() + ")", withDefaultTagger, withReferenceTags, withoutTags);
        REPORT_TEXT.append(String.format(Locale.ROOT, "  %.2f ms per sentence (default tagger, first pass)%n%n",
                millisPerSentence));

        assertThat(withReferenceTags.sentenceMatchRate()).isGreaterThanOrEqualTo(0.99);
        assertThat(withDefaultTagger.sentenceMatchRate()).isGreaterThanOrEqualTo(0.99);
        assertThat(withDefaultTagger.tokenMatchRate()).isGreaterThanOrEqualTo(0.999);
    }

    @Test
    void normalizingNormalizedTextChangesNothing() throws IOException {
        // speech synthesizers split normalize(text) into sentences and phonemize each, which normalizes again
        List<String> changed = new ArrayList<>();
        for (String name : List.of("g2p-en-us-extra.json", "g2p-en-us-harvard.json")) {
            for (JsonNode entry : fixture(name).get("entries")) {
                String once = defaultPhonemizer.normalize(entry.get("input").asText());
                if (!defaultPhonemizer.normalize(once).equals(once)) {
                    changed.add(once);
                }
            }
        }
        assertThat(changed).isEmpty();
    }

    @Test
    void numbersDatesAndNamesMatchTheReference() throws IOException {
        JsonNode entries = fixture("g2p-en-us-extra.json").get("entries");

        Parity withDefaultTagger = measure(entries, defaultPhonemizer, false);
        Parity withReferenceTags = measure(entries, referenceTagged, true);
        Parity withoutTags = measure(entries, untagged, false);
        report("Numbers, dates, names, abbreviations (" + entries.size() + ")",
                withDefaultTagger, withReferenceTags, withoutTags);

        assertThat(withDefaultTagger.normalizedMatchRate()).isEqualTo(1.0);
        assertThat(withReferenceTags.sentenceMatchRate()).isGreaterThanOrEqualTo(0.99);
        assertThat(withDefaultTagger.sentenceMatchRate()).isGreaterThanOrEqualTo(0.98);
    }

    @Test
    void documentedExampleHolds() {
        assertThat(defaultPhonemizer.phonemize("The meeting is at 3:45pm."))
                .isEqualTo("ðə mˈiTɪŋ ɪz æt θɹˈi fˌɔɹTifˈIv pˌiˈɛm.");
        assertThat(defaultPhonemizer.phonemize("Rock 'n' roll never dies."))
                .isEqualTo("ɹˈɑk ən ɹˈOl nˈɛvəɹ dˈIz.");
    }

    @Test
    void neuralFallbackSpellsWordsOutsideTheDictionaries() {
        PhonemizedText text = defaultPhonemizer.phonemizeDetailed("Srinivasa Ramanujan");

        // the greedy output of the PyTorch model, from the reference fixtures
        assertThat(text.phonemes()).isEqualTo("sɹˌɪnəvˈɑsə ɹˌɑmənjˈuʤən");
        assertThat(text.tokens()).extracting(PhonemizedToken::source)
                .containsExactly(PhonemeSource.NEURAL, PhonemeSource.NEURAL);
    }

    @Test
    void homographsAreReadByTheirPartOfSpeech() throws IOException {
        JsonNode items = fixture("g2p-en-us-homographs.json").get("items");

        int spacyCorrect = 0;
        for (JsonNode item : items) {
            spacyCorrect += item.get("spacy_correct").asBoolean() ? 1 : 0;
        }
        Homographs withoutTags = homographs(items, untagged);
        Homographs withDefaultTagger = homographs(items, defaultPhonemizer);

        StringBuilder out = new StringBuilder();
        out.append("== Homographs (#258 set, ").append(items.size()).append(" sentences)\n");
        out.append(String.format(Locale.ROOT, "  no tags (DEFAULT reading): %d/%d = %.1f%%%n",
                withoutTags.correct, items.size(), 100.0 * withoutTags.correct / items.size()));
        out.append(String.format(Locale.ROOT, "  default tagger (heuristic): %d/%d = %.1f%%%n",
                withDefaultTagger.correct, items.size(), 100.0 * withDefaultTagger.correct / items.size()));
        out.append(String.format(Locale.ROOT, "  misaki + spaCy (reference): %d/%d = %.1f%%%n",
                spacyCorrect, items.size(), 100.0 * spacyCorrect / items.size()));
        out.append("  default tagger misses:\n");
        withDefaultTagger.misses.forEach(m -> out.append("    ").append(m).append('\n'));
        REPORT_TEXT.append(out).append('\n');

        assertThat(withDefaultTagger.correct).isGreaterThan(withoutTags.correct);
        assertThat((double) withDefaultTagger.correct / items.size()).isGreaterThanOrEqualTo(0.95);
    }

    // --- parity ----------------------------------------------------------------------------------------------

    private record Parity(int sentences, int sentenceMatches, int normalizedMatches, int tokens, int tokenMatches,
                          long editDistance, long referenceLength, List<String> mismatches) {

        double sentenceMatchRate() {
            return (double) sentenceMatches / sentences;
        }

        double normalizedMatchRate() {
            return (double) normalizedMatches / sentences;
        }

        double tokenMatchRate() {
            return (double) tokenMatches / tokens;
        }

        double phonemeErrorRate() {
            return (double) editDistance / referenceLength;
        }
    }

    private static Parity measure(JsonNode entries, EnglishPhonemizer phonemizer, boolean referenceTags) {
        int sentenceMatches = 0;
        int normalizedMatches = 0;
        int tokens = 0;
        int tokenMatches = 0;
        long distance = 0;
        long length = 0;
        List<String> mismatches = new ArrayList<>();
        for (JsonNode entry : entries) {
            String expected = entry.get("phonemes").asText();
            if (referenceTags) {
                REFERENCE_TAGGER.use(entry);
            }
            PhonemizedText actual = phonemizer.phonemizeDetailed(entry.get("input").asText());
            if (actual.phonemes().equals(expected)) {
                sentenceMatches++;
            } else {
                mismatches.add(entry.get("input").asText() + "\n      expected " + expected
                        + "\n      actual   " + actual.phonemes()
                        + "\n      tokens   " + tokenDiff(entry.get("tokens"), actual.tokens()));
            }
            if (actual.text().equals(entry.get("normalized").asText())) {
                normalizedMatches++;
            }
            Map<Integer, PhonemizedToken> byOffset = byOffset(actual.tokens());
            int offset = 0;
            for (JsonNode reference : entry.get("tokens")) {
                String text = reference.get(0).asText();
                tokens++;
                PhonemizedToken mine = byOffset.get(offset);
                String referencePhonemes = reference.get(3).isNull() ? "" : reference.get(3).asText();
                if (mine != null && mine.text().equals(text)
                        && referencePhonemes.equals(mine.phonemes() == null ? "" : mine.phonemes())) {
                    tokenMatches++;
                }
                offset += text.length() + reference.get(2).asText().length();
            }
            distance += editDistance(expected, actual.phonemes());
            length += expected.codePointCount(0, expected.length());
        }
        return new Parity(entries.size(), sentenceMatches, normalizedMatches, tokens, tokenMatches, distance, length,
                mismatches);
    }

    private static Map<Integer, PhonemizedToken> byOffset(List<PhonemizedToken> tokens) {
        Map<Integer, PhonemizedToken> map = new LinkedHashMap<>();
        int offset = 0;
        for (PhonemizedToken token : tokens) {
            map.put(offset, token);
            offset += token.text().length() + token.whitespace().length();
        }
        return map;
    }

    private static String tokenDiff(JsonNode reference, List<PhonemizedToken> actual) {
        Map<Integer, PhonemizedToken> byOffset = byOffset(actual);
        StringBuilder diff = new StringBuilder();
        int offset = 0;
        for (JsonNode token : reference) {
            String text = token.get(0).asText();
            String expected = token.get(3).isNull() ? "" : token.get(3).asText();
            PhonemizedToken mine = byOffset.get(offset);
            String got = mine == null ? "<split differently>" : mine.text() + "/" + mine.tag() + "=" + mine.phonemes();
            if (mine == null || !mine.text().equals(text) || !expected.equals(mine.phonemes() == null ? ""
                    : mine.phonemes())) {
                diff.append(String.format("[%s/%s=%s vs %s] ", text, token.get(1).asText(), expected, got));
            }
            offset += text.length() + token.get(2).asText().length();
        }
        return diff.toString();
    }

    private static void report(String title, Parity withDefaultTagger, Parity withReferenceTags, Parity withoutTags) {
        StringBuilder out = new StringBuilder("== ").append(title).append('\n');
        line(out, "default tagger", withDefaultTagger);
        line(out, "reference (spaCy) tags", withReferenceTags);
        line(out, "no tags", withoutTags);
        out.append("  mismatches with reference tags:\n");
        withReferenceTags.mismatches().forEach(m -> out.append("    ").append(m).append('\n'));
        out.append("  mismatches with the default tagger:\n");
        withDefaultTagger.mismatches().forEach(m -> out.append("    ").append(m).append('\n'));
        REPORT_TEXT.append(out).append('\n');
    }

    private static void line(StringBuilder out, String name, Parity p) {
        out.append(String.format(Locale.ROOT,
                "  %-24s sentences %d/%d (%.1f%%), tokens %d/%d (%.2f%%), phoneme edit distance %d / %d "
                        + "chars (%.2f%%), normalized text %d/%d%n",
                name, p.sentenceMatches(), p.sentences(), 100 * p.sentenceMatchRate(), p.tokenMatches(), p.tokens(),
                100 * p.tokenMatchRate(), p.editDistance(), p.referenceLength(), 100 * p.phonemeErrorRate(),
                p.normalizedMatches(), p.sentences()));
    }

    // --- homographs ------------------------------------------------------------------------------------------

    private record Homographs(int correct, List<String> misses) {
    }

    private static Homographs homographs(JsonNode items, EnglishPhonemizer phonemizer) {
        int correct = 0;
        List<String> misses = new ArrayList<>();
        for (JsonNode item : items) {
            String word = item.get("word").asText();
            int index = item.get("index").asInt();
            int occurrence = 0;
            for (int i = 0; i < index; i++) {
                if (item.get("tokens").get(i).asText().equalsIgnoreCase(word)) {
                    occurrence++;
                }
            }
            PhonemizedText text = phonemizer.phonemizeDetailed(item.get("sentence").asText());
            PhonemizedToken found = null;
            int seen = 0;
            for (PhonemizedToken token : text.tokens()) {
                if (token.text().equalsIgnoreCase(word)) {
                    if (seen++ == occurrence) {
                        found = token;
                        break;
                    }
                }
            }
            String expected = item.get("expected_phonemes").asText();
            if (found != null && expected.equals(found.phonemes())) {
                correct++;
            } else {
                misses.add(item.get("sentence").asText() + " -> " + (found == null ? "?" : found.tag() + " "
                        + found.phonemes()) + ", expected " + item.get("expected_key").asText() + " " + expected);
            }
        }
        return new Homographs(correct, misses);
    }

    // --- helpers ---------------------------------------------------------------------------------------------

    /**
     * Gives the reference's spaCy tag to each token, by the character offset of the token in the normalized text.
     * The reference tokens are misaki's merged tokens, so the pieces of a word ("ca" and "n't") share its tag.
     */
    private static final class ReferenceTagger implements PosTagger {

        private final List<int[]> spans = new ArrayList<>();
        private final List<String> spanTags = new ArrayList<>();
        private String normalized = "";
        private int cursor;

        void use(JsonNode entry) {
            spans.clear();
            spanTags.clear();
            normalized = entry.get("normalized").asText();
            cursor = 0;
            int offset = 0;
            for (JsonNode token : entry.get("tokens")) {
                String text = token.get(0).asText();
                spans.add(new int[]{offset, offset + text.length()});
                spanTags.add(token.get(1).asText());
                offset += text.length() + token.get(2).asText().length();
            }
        }

        @Override
        public List<String> tag(List<String> tokens) {
            List<String> tags = new ArrayList<>(tokens.size());
            for (String token : tokens) {
                int at = normalized.indexOf(token, cursor);
                String tag = null;
                if (at >= 0) {
                    cursor = at + token.length();
                    for (int i = 0; i < spans.size(); i++) {
                        if (spans.get(i)[0] <= at && at < spans.get(i)[1]) {
                            tag = spanTags.get(i);
                            break;
                        }
                    }
                }
                tags.add(tag);
            }
            return tags;
        }
    }

    private static JsonNode fixture(String name) throws IOException {
        try (InputStream in = EnglishPhonemizerModelTest.class.getResourceAsStream("/fixtures/" + name)) {
            assertThat(in).as(name).isNotNull();
            return MAPPER.readTree(in);
        }
    }

    /** Levenshtein distance over code points. */
    private static int editDistance(String a, String b) {
        int[] x = a.codePoints().toArray();
        int[] y = b.codePoints().toArray();
        int[] previous = new int[y.length + 1];
        int[] current = new int[y.length + 1];
        for (int j = 0; j <= y.length; j++) {
            previous[j] = j;
        }
        for (int i = 1; i <= x.length; i++) {
            current[0] = i;
            for (int j = 1; j <= y.length; j++) {
                int substitution = previous[j - 1] + (x[i - 1] == y[j - 1] ? 0 : 1);
                current[j] = Math.min(substitution, Math.min(previous[j], current[j - 1]) + 1);
            }
            int[] swap = previous;
            previous = current;
            current = swap;
        }
        return previous[y.length];
    }
}
