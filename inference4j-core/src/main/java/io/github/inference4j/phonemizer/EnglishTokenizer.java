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
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Splits English text into words and punctuation the way spaCy's English tokenizer does for the cases the
 * phonemizer depends on: sentence punctuation and quotes split off, clitics split ({@code can't -> ca n't},
 * {@code it's -> it 's}), hyphens between letters split, abbreviations ({@code Dr.}, {@code U.S.}, {@code A.})
 * kept whole. Also gives the closed-class tags (punctuation, determiners, {@code I}, {@code to}, {@code in},
 * numbers, acronyms) that the misaki rules read, so that words such as "a" and "the" are read right without a
 * part-of-speech model.
 */
final class EnglishTokenizer {

    /** A token and the whitespace that follows it ({@code " "} or {@code ""}). */
    record Token(String text, String whitespace) {
    }

    private static final String PREFIX_CHARS = "\"'([{“‘«¿¡$£€¥#&*_<…`´„‚";
    private static final String SUFFIX_CHARS = ",:;!?\"')]}”’»…%`´>";
    private static final Set<String> CLITICS = Set.of("'s", "'re", "'ve", "'ll", "'d", "'m");
    /** Abbreviations kept whole, matched as written: "Sun." is Sunday, "sun." ends a sentence. */
    private static final Set<String> ABBREVIATIONS = Set.of(
            "Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Mt.", "Jr.", "Sr.", "Prof.", "Rev.", "Hon.", "Gen.", "Col.",
            "Lt.", "Sgt.", "Capt.", "Gov.", "Sen.", "Rep.", "Inc.", "Ltd.", "Co.", "Corp.", "Bros.", "No.",
            "vs.", "etc.", "e.g.", "i.e.", "a.m.", "p.m.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.",
            "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "Mon.", "Tue.", "Wed.", "Thu.", "Fri.", "Sat.", "Sun.");
    private static final Set<String> NUMBER_WORDS = Set.of(
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
            "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
            "billion", "trillion");

    private EnglishTokenizer() {
    }

    /** Tokenizes {@code text}; runs of whitespace count as one space. */
    static List<Token> tokenize(String text) {
        List<Token> tokens = new ArrayList<>();
        String[] chunks = text.strip().split("\\s+");
        for (int c = 0; c < chunks.length; c++) {
            String chunk = chunks[c];
            if (chunk.isEmpty()) {
                continue;
            }
            List<String> pieces = split(chunk);
            for (int i = 0; i < pieces.size(); i++) {
                boolean last = i == pieces.size() - 1;
                tokens.add(new Token(pieces.get(i), last && c < chunks.length - 1 ? " " : ""));
            }
        }
        return tokens;
    }

    private static List<String> split(String chunk) {
        List<String> prefixes = new ArrayList<>();
        List<String> suffixes = new ArrayList<>();
        String s = chunk;
        while (!s.isEmpty() && !isException(s)) {
            if (s.length() > 1 && PREFIX_CHARS.indexOf(s.charAt(0)) >= 0) {
                prefixes.add(s.substring(0, 1));
                s = s.substring(1);
                continue;
            }
            String suffix = suffix(s);
            if (suffix != null) {
                suffixes.add(0, suffix);
                s = s.substring(0, s.length() - suffix.length());
                continue;
            }
            break;
        }
        List<String> out = new ArrayList<>(prefixes);
        if (!s.isEmpty()) {
            out.addAll(infixes(s));
        }
        out.addAll(suffixes);
        return out;
    }

    private static boolean isException(String s) {
        if (ABBREVIATIONS.contains(s) || s.equals("'n'") || s.equals("’n’")) {
            return true;
        }
        // single letters and letter-dot runs: "A.", "U.S.", "G."
        return s.length() >= 2 && s.endsWith(".") && s.matches("(?:\\p{L}\\.)+");
    }

    private static String suffix(String s) {
        if (s.length() < 2) {
            return null;
        }
        String lower = s.toLowerCase(Locale.ROOT).replace('’', '\'');
        if (lower.endsWith("n't") && s.length() > 3 && Character.isLetter(s.charAt(s.length() - 4))) {
            return s.substring(s.length() - 3);
        }
        for (String clitic : CLITICS) {
            if (lower.endsWith(clitic) && s.length() > clitic.length()
                    && Character.isLetterOrDigit(s.charAt(s.length() - clitic.length() - 1))) {
                return s.substring(s.length() - clitic.length());
            }
        }
        char last = s.charAt(s.length() - 1);
        if (s.endsWith("...")) {
            return s.length() > 3 ? "..." : null;
        }
        if (SUFFIX_CHARS.indexOf(last) >= 0) {
            return s.substring(s.length() - 1);
        }
        if (last == '.') {
            char before = s.charAt(s.length() - 2);
            if (Character.isLowerCase(before) || Character.isDigit(before) || "%²-+\"')]".indexOf(before) >= 0) {
                return ".";
            }
            if (s.length() >= 3 && Character.isUpperCase(before) && Character.isUpperCase(s.charAt(s.length() - 3))) {
                return ".";
            }
        }
        return null;
    }

    /** Splits hyphens between letters ("well-known") and ellipses inside a word. */
    private static List<String> infixes(String s) {
        List<String> out = new ArrayList<>();
        int start = 0;
        for (int i = 1; i < s.length() - 1; i++) {
            char c = s.charAt(i);
            boolean hyphen = (c == '-' || c == '–' || c == '—' || c == '~')
                    && Character.isLetterOrDigit(s.charAt(i - 1)) && Character.isLetter(s.charAt(i + 1));
            if (hyphen) {
                out.add(s.substring(start, i));
                out.add(String.valueOf(c));
                start = i + 1;
            }
        }
        out.add(s.substring(start));
        return out;
    }

    /**
     * Closed-class tags (Penn Treebank) for the tokens the misaki rules read through their tag; {@code null} for
     * the rest.
     */
    static List<String> closedClassTags(List<Token> tokens) {
        List<String> tags = new ArrayList<>(tokens.size());
        for (int i = 0; i < tokens.size(); i++) {
            tags.add(closedClassTag(tokens, i));
        }
        return tags;
    }

    private static String closedClassTag(List<Token> tokens, int i) {
        String text = tokens.get(i).text();
        String next = i + 1 < tokens.size() ? tokens.get(i + 1).text() : null;
        boolean nextIsWord = next != null && Character.isLetterOrDigit(next.charAt(0));
        String punctuation = punctuationTag(tokens, i);
        if (punctuation != null) {
            return punctuation;
        }
        switch (text) {
            case "a", "A", "an", "An", "AN" -> {
                return nextIsWord ? "DT" : "NN";
            }
            case "the", "The", "THE" -> {
                return "DT";
            }
            case "I" -> {
                return "PRP";
            }
            case "to", "To", "TO" -> {
                return "TO";
            }
            case "in", "In", "IN" -> {
                // "came in to thresh": a particle, read stressed
                return nextIsWord && !"to".equalsIgnoreCase(next) ? "IN" : "RP";
            }
            case "by", "By", "BY" -> {
                return nextIsWord ? "IN" : "RB";
            }
            case "vs", "vs.", "Vs", "Vs.", "VS", "VS." -> {
                return "IN";
            }
            default -> {
            }
        }
        if (text.chars().anyMatch(Character::isDigit)) {
            return "CD";
        }
        if (NUMBER_WORDS.contains(text.toLowerCase(Locale.ROOT))) {
            return "CD";
        }
        if (text.length() >= 2 && text.chars().allMatch(Character::isLetter)
                && text.equals(text.toUpperCase(Locale.ROOT))) {
            return "NNP";
        }
        return null;
    }

    private static String punctuationTag(List<Token> tokens, int i) {
        String text = tokens.get(i).text();
        boolean joinedLeft = i > 0 && tokens.get(i - 1).whitespace().isEmpty();
        boolean joinedRight = !tokens.get(i).whitespace().isEmpty() ? false : i + 1 < tokens.size();
        switch (text) {
            case ".", "!", "?" -> {
                return ".";
            }
            case "," -> {
                return ",";
            }
            case ";", ":", "...", "…", "--", "—", "–" -> {
                return ":";
            }
            case "-" -> {
                return joinedLeft && joinedRight ? "HYPH" : ":";
            }
            case "(", "[", "{" -> {
                return "-LRB-";
            }
            case ")", "]", "}" -> {
                return "-RRB-";
            }
            case "“", "``" -> {
                return "``";
            }
            case "”" -> {
                return "''";
            }
            case "\"" -> {
                return joinedRight && !joinedLeft ? "``" : (i == 0 ? "``" : "''");
            }
            case "'", "‘", "’" -> {
                if (joinedRight && Character.isDigit(tokens.get(i + 1).text().charAt(0))) {
                    // the apostrophe of a shortened year, "'90s"
                    return null;
                }
                if (joinedLeft && i > 0 && tokens.get(i - 1).text().toLowerCase(Locale.ROOT).endsWith("s")) {
                    return "POS";
                }
                return joinedRight && !joinedLeft ? "``" : "''";
            }
            case "$", "£", "€" -> {
                return "$";
            }
            case "#" -> {
                return "#";
            }
            default -> {
                return null;
            }
        }
    }
}
