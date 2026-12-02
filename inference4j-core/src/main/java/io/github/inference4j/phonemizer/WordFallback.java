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

import io.github.inference4j.phonemizer.MisakiG2P.FallbackResult;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Says the words misaki's lexicon cannot: CMUdict (in misaki's alphabet) first, then the BART G2P model.
 * Digits are spoken one by one, accents are folded ("café" as "cafe"), and characters with nothing to say are
 * skipped.
 *
 * <p>Ported from Kitten TTS 2's English front end ({@code kittenml/kittentts2_tiny/frontend/english.py}, class
 * {@code Fallback}, https://github.com/KittenML/KittenTTS, Apache-2.0), which replaced espeak with these two
 * stages. CMUdict comes first because the BART guesses names poorly on its own.
 *
 * <p>Thread-safe.
 */
final class WordFallback {

    private static final String[] DIGITS = {
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"
    };
    // Latin letters NFKD does not decompose; without this "Søren" reaches the lookup as "S" and "ren"
    private static final Map<Character, String> TRANSLITERATIONS = Map.ofEntries(
            Map.entry('ø', "o"), Map.entry('Ø', "O"), Map.entry('ß', "ss"), Map.entry('æ', "ae"),
            Map.entry('Æ', "AE"), Map.entry('œ', "oe"), Map.entry('Œ', "OE"), Map.entry('ł', "l"),
            Map.entry('Ł', "L"), Map.entry('đ', "d"), Map.entry('Đ', "D"), Map.entry('’', "'"));

    private final Map<String, String> cmu;
    private final G2pBart bart;
    private final Pattern pieces;

    /**
     * @param cmu  CMUdict in misaki's alphabet, lowercase keys
     * @param bart the neural G2P, or {@code null} to leave words outside CMUdict unsaid
     * @param letters the characters a word may contain (the BART's graphemes)
     */
    WordFallback(Map<String, String> cmu, G2pBart bart, String letters) {
        this.cmu = cmu;
        this.bart = bart;
        StringBuilder letterClass = new StringBuilder();
        for (char c : letters.toCharArray()) {
            if (!Character.isLetterOrDigit(c)) {
                letterClass.append('\\');
            }
            letterClass.append(c);
        }
        this.pieces = Pattern.compile("(\\d+)|([" + letterClass + "]+)|(.)",
                Pattern.DOTALL | Pattern.UNICODE_CHARACTER_CLASS);
    }

    /** misaki's fallback hook: the phonemes of a token's text, or {@code null} when nothing can be said. */
    FallbackResult apply(MisakiG2P.MToken token) {
        return say(token.text);
    }

    FallbackResult say(String text) {
        StringBuilder folded = new StringBuilder();
        for (char c : text.toCharArray()) {
            String t = TRANSLITERATIONS.get(c);
            folded.append(t != null ? t : String.valueOf(c));
        }
        String decomposed = Normalizer.normalize(folded.toString(), Normalizer.Form.NFKD);
        StringBuilder plain = new StringBuilder();
        decomposed.codePoints()
                .filter(cp -> Character.getType(cp) != Character.NON_SPACING_MARK
                        && Character.getType(cp) != Character.ENCLOSING_MARK
                        && Character.getType(cp) != Character.COMBINING_SPACING_MARK)
                .forEach(plain::appendCodePoint);
        List<String> out = new ArrayList<>();
        boolean[] usedBart = {false};
        boolean[] usedCmu = {false};
        Matcher m = pieces.matcher(plain);
        while (m.find()) {
            if (m.group(1) != null) {
                List<String> digits = new ArrayList<>();
                for (char d : m.group(1).toCharArray()) {
                    digits.add(word(DIGITS[Character.digit(d, 10)], usedCmu, usedBart));
                }
                out.add(String.join(" ", digits));
            } else if (m.group(2) != null) {
                String letters = strip(m.group(2));
                if (!letters.isEmpty()) {
                    out.add(word(letters, usedCmu, usedBart));
                }
            }
        }
        String phonemes = String.join(" ", out.stream().filter(p -> p != null && !p.isEmpty()).toList());
        if (phonemes.isEmpty()) {
            return null;
        }
        PhonemeSource source = usedBart[0] ? PhonemeSource.NEURAL : PhonemeSource.CMUDICT;
        return new FallbackResult(phonemes, source);
    }

    /** One spelled word: CMUdict whole, else its hyphen parts, else the BART. */
    private String word(String word, boolean[] usedCmu, boolean[] usedBart) {
        String ps = cmuLookup(word);
        if (ps == null && word.contains("-")) {
            List<String> parts = new ArrayList<>();
            for (String part : word.split("-")) {
                if (!part.isEmpty()) {
                    parts.add(word(part, usedCmu, usedBart));
                }
            }
            return String.join(" ", parts);
        }
        if (ps != null && !ps.isEmpty()) {
            usedCmu[0] = true;
            return ps;
        }
        if (bart == null) {
            return "";
        }
        usedBart[0] = true;
        return bart.spell(word);
    }

    private String cmuLookup(String word) {
        String w = word.toLowerCase(Locale.ROOT);
        String ps = cmu.get(w);
        if (ps != null) {
            return ps;
        }
        if (w.endsWith("'s")) {
            String stem = cmu.get(w.substring(0, w.length() - 2));
            if (stem != null && !stem.isEmpty()) {
                char last = stem.charAt(stem.length() - 1);
                return stem + ("ptkfθ".indexOf(last) >= 0 ? "s" : "szʃʒʧʤ".indexOf(last) >= 0 ? "ᵻz" : "z");
            }
        }
        return null;
    }

    private static String strip(String s) {
        int start = 0;
        int end = s.length();
        while (start < end && "'-.".indexOf(s.charAt(start)) >= 0) {
            start++;
        }
        while (end > start && "'-.".indexOf(s.charAt(end - 1)) >= 0) {
            end--;
        }
        return s.substring(start, end);
    }
}
