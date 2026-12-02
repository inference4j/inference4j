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
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Tags homographs from the words around them, without a model: "to record" (verb), "a new record" (noun),
 * "I read it yesterday" (past), "a close friend" (adjective). Only the given homographs are tagged, with the
 * Penn Treebank tags the lexicon lookup reads ({@code VB}, {@code VBD}, {@code VBN}, {@code NN}, {@code JJ},
 * {@code DT}); every other token gets {@code null}.
 *
 * <p>Rules from inference4j's homograph study (issue #258, "heuristic v2"): about 96% of homographs right on a
 * hand-written test set and 93% on the homographs of UD English EWT, against 49% and 82% with no tag.
 *
 * <p>{@link EnglishPhonemizer} uses it by default. Build one yourself to combine it with another tagger, for example
 * to fill the tokens it leaves untagged:
 *
 * <pre>{@code
 * try (var phonemizer = EnglishPhonemizer.builder().build()) {
 *     var rules = new HeuristicPosTagger(phonemizer.homographs());
 *     PosTagger combined = tokens -> {
 *         List<String> tags = rules.tag(tokens);
 *         // replace null tags with another tagger's tags here
 *         return tags;
 *     };
 * }
 * }</pre>
 *
 * <p>Thread-safe: holds no state besides the immutable word set.
 */
public final class HeuristicPosTagger implements PosTagger {

    private static final Set<String> DETERMINERS = set(
            "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
            "some", "any", "no", "every", "each", "another", "either", "neither", "whose", "several", "many", "much",
            "few", "such", "first", "last", "next", "'s", "’s", "most", "all");
    private static final Set<String> NUMBERS = set(
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand");
    private static final Set<String> PREPOSITIONS = set(
            "of", "in", "on", "at", "for", "with", "from", "by", "about", "into", "onto", "over", "under", "without",
            "during", "after", "before", "between", "through", "against", "like", "per", "via", "near", "across");
    private static final Set<String> MODALS = set(
            "can", "could", "will", "would", "shall", "should", "may", "might", "must", "'ll", "’ll", "ca", "wo",
            "cannot", "do", "does", "did", "please", "let's", "lets");
    private static final Set<String> HAVE = set("have", "has", "had", "having", "'ve", "’ve");
    private static final Set<String> BE = set(
            "am", "is", "are", "was", "were", "be", "been", "being", "'re", "’re", "'m", "’m");
    private static final Set<String> SUBJECT_PRONOUNS = set("i", "you", "we", "they", "he", "she", "it", "who");
    private static final Set<String> THIRD_SINGULAR = set("he", "she", "it");
    private static final Set<String> OBJECT_STARTERS = objectStarters();
    private static final Set<String> INTENSIFIERS = set(
            "very", "so", "too", "quite", "rather", "extremely", "more", "most", "less", "pretty", "fairly");
    private static final Set<String> SKIPPED_ADVERBS = set(
            "not", "n't", "n’t", "never", "also", "always", "often", "usually", "sometimes", "rarely", "just",
            "still", "really", "already", "ever", "soon", "then", "all", "both", "only", "even", "finally", "once");
    private static final Set<String> IRREGULAR_PLURALS = set(
            "children", "people", "men", "women", "police", "mice", "feet", "teeth");
    private static final Set<String> PAST_CUES = set(
            "yesterday", "ago", "last", "was", "were", "had", "did", "earlier", "previously");
    /** Homographs whose adjective use is common; in modifier position ("a close friend") they get JJ. */
    private static final Set<String> ADJECTIVE_WORDS = set(
            "close", "live", "content", "minute", "separate", "perfect", "invalid", "moderate", "deliberate",
            "elaborate", "compact", "present", "alternate", "intimate", "appropriate", "legitimate", "used");
    /** Words that may follow a modifier without being its head noun ("a minute later"). */
    private static final Set<String> NON_HEAD = set(
            "later", "ago", "earlier", "longer", "more", "less", "left", "past", "or", "and", "of", "to");
    private static final Set<String> FUNCTION_WORDS = functionWords();
    private static final Set<String> PAST_PARTICIPLE_SAME_AS_BASE = set("read", "wound", "used");

    private final Set<String> homographs;

    /**
     * Creates a tagger for the given homographs.
     *
     * @param homographs the lowercase words to tag, usually {@link EnglishPhonemizer#homographs()}
     */
    public HeuristicPosTagger(Set<String> homographs) {
        this.homographs = Set.copyOf(homographs);
    }

    @Override
    public List<String> tag(List<String> tokens) {
        List<String> lower = new ArrayList<>(tokens.size());
        for (String token : tokens) {
            lower.add(token.toLowerCase(Locale.ROOT));
        }
        List<String> tags = new ArrayList<>(tokens.size());
        for (int i = 0; i < lower.size(); i++) {
            String token = tokens.get(i);
            boolean acronym = token.length() > 1 && token.equals(token.toUpperCase(Locale.ROOT));
            String word = lower.get(i);
            if (acronym) {
                tags.add(null);
            } else if (homographs.contains(word)) {
                tags.add(tagWord(tokens, lower, i));
            } else {
                tags.add(inflectionTag(word));
            }
        }
        return tags;
    }

    private static String tagWord(List<String> tokens, List<String> lower, int i) {
        String w = lower.get(i);
        String rawPrev = at(lower, i - 1);
        String n = at(lower, i + 1);
        if (w.equals("that")) {
            return tagThat(lower, i);
        }
        String modifier = ADJECTIVE_WORDS.contains(w) && isContent(n) ? "JJ" : "NN";

        // R1 intensifier right before: "very close", "so content"
        if (INTENSIFIERS.contains(rawPrev)) {
            return "JJ";
        }
        // skip pre-verbal adverbs and negation to find the governing word: "do not tear", "often tear"
        int j = i - 1;
        while (j >= 0 && SKIPPED_ADVERBS.contains(lower.get(j))) {
            j--;
        }
        String p = at(lower, j);

        // R2 infinitive marker: "to record"
        if ("to".equals(p)) {
            return "VB";
        }
        // R3 modal, do-support, please, let's: "will record", "did object", "please close"
        if (MODALS.contains(p)) {
            return "VB";
        }
        // R4 perfect: "have read", "had wound"
        if (HAVE.contains(p) && PAST_PARTICIPLE_SAME_AS_BASE.contains(w)) {
            return "VBN";
        }
        // R5 passive or predicative after be: "was read" (VBN), "is close" (JJ)
        if (BE.contains(p)) {
            if (w.equals("read") || w.equals("wound")) {
                return "VBN";
            }
            if (w.equals("used")) {
                // "is used to it" (adjective) vs "is used to determine" (passive)
                String n2 = at(lower, i + 2);
                return "to".equals(n) && OBJECT_STARTERS.contains(n2) ? "JJ" : "VBN";
            }
            return "JJ";
        }
        // R5b "used to" outside a be-passive is the habitual past: "my grandfather used to play"
        if (w.equals("used") && "to".equals(n)) {
            return "VBD";
        }
        // R6 determiner, possessive or number before: noun, or adjective in modifier position
        if (NUMBERS.contains(p) || (p != null && isDigits(p))) {
            return "NN";
        }
        if (DETERMINERS.contains(p)) {
            return modifier;
        }
        // R7 preposition before: "in use", "of produce", "for close friends"
        if (PREPOSITIONS.contains(p)) {
            return modifier;
        }
        // R8 subject pronoun before: "they record", "I read" (tense from cues); "have you read" -> participle
        if (SUBJECT_PRONOUNS.contains(p)) {
            String beforeSubject = at(lower, j - 1);
            if ((HAVE.contains(beforeSubject) || BE.contains(beforeSubject))
                    && PAST_PARTICIPLE_SAME_AS_BASE.contains(w)) {
                return "VBN";
            }
            return verbTag(w, p, lower);
        }
        String p2 = at(lower, j - 1);
        // R8b a name before, not at the start of the sentence: "Szczepanski lives in", "Mrs. Brown live on"
        if (j >= 1 && j == i - 1 && isCapitalized(tokens.get(j)) && !DETERMINERS.contains(p)
                && !SUBJECT_PRONOUNS.contains(p)) {
            return verbTag(w, p, lower);
        }
        // R9 plural noun subject before, at the start or after a determiner: "the shops close", "metals contract"
        if (p != null && looksPluralNoun(p) && (p2 == null || DETERMINERS.contains(p2) || !isAlpha(p2))) {
            return verbTag(w, p, lower);
        }
        // R9b determiner or preposition + adjective before: "a poor excuse", "with strong contents"
        if (isContent(p) && (DETERMINERS.contains(p2) || (PREPOSITIONS.contains(p2) && !looksPluralNoun(p)))) {
            return modifier;
        }
        // R9c followed by be, have or a modal: subject noun, "local produce is"
        if (BE.contains(n) || HAVE.contains(n)
                || (MODALS.contains(n) && !Set.of("please", "do", "did", "does").contains(n))) {
            return "NN";
        }
        // R10 sentence start (imperative) followed by an object: "Record the meeting", "Close it"
        if (p == null && OBJECT_STARTERS.contains(n)) {
            return "VB";
        }
        // R11 followed by "of": "the close of", "use of"
        if ("of".equals(n)) {
            return "NN";
        }
        // R12 followed by an object starter: "... and record the show"
        if (OBJECT_STARTERS.contains(n) && !"that".equals(n) && !"this".equals(n)) {
            return "VB";
        }
        // R13 adjective in front of a noun after a non-determiner: "examined minute particles"
        if (ADJECTIVE_WORDS.contains(w) && isContent(n) && !NON_HEAD.contains(n)) {
            return "JJ";
        }
        return null;
    }

    /**
     * Past and {@code -ing} forms of homographs take the verb reading ("lived", "recording", "presented"); the
     * lexicon reads them through its {@code -ed} and {@code -ing} rules with this tag.
     */
    private String inflectionTag(String word) {
        int n = word.length();
        if (n > 4 && word.endsWith("ed") && (homographs.contains(word.substring(0, n - 1))
                || homographs.contains(word.substring(0, n - 2)))) {
            return "VBD";
        }
        if (n > 5 && word.endsWith("ing") && (homographs.contains(word.substring(0, n - 3))
                || homographs.contains(word.substring(0, n - 3) + "e"))) {
            return "VBG";
        }
        return null;
    }

    /**
     * "that" is read stressed as a demonstrative ({@code DT}: "that year", "equal to that") and weak as a
     * conjunction or relative pronoun ("sure that one war", "an X that meant").
     */
    private static String tagThat(List<String> lower, int i) {
        String p = at(lower, i - 1);
        String n = at(lower, i + 1);
        if (n == null || !isAlpha(n) || BE.contains(n) || HAVE.contains(n) || MODALS.contains(n)) {
            return "DT";
        }
        if (p == null || PREPOSITIONS.contains(p) || "to".equals(p) || BE.contains(p) || !isAlpha(p)) {
            return "DT";
        }
        if (SUBJECT_PRONOUNS.contains(n) || DETERMINERS.contains(n) || NUMBERS.contains(n)
                || Set.of("there", "me", "him", "them", "us").contains(n)) {
            return "IN";
        }
        if (isContent(p) && (n.endsWith("ed") || n.endsWith("s"))) {
            return "WDT";
        }
        return "DT";
    }

    /** Tense for a verb whose past form equals the base form (read, wound). */
    private static String verbTag(String word, String prev, List<String> lower) {
        if (word.equals("wound") || word.equals("used")) {
            return "VBD";
        }
        if (word.equals("read")) {
            if (THIRD_SINGULAR.contains(prev) || lower.stream().anyMatch(PAST_CUES::contains)) {
                return "VBD";
            }
        }
        return "VB";
    }

    private static boolean isCapitalized(String word) {
        return word.length() > 1 && Character.isUpperCase(word.charAt(0)) && isAlpha(word.substring(1))
                && word.substring(1).equals(word.substring(1).toLowerCase(Locale.ROOT));
    }

    private static boolean isContent(String word) {
        return word != null && isAlpha(word) && !FUNCTION_WORDS.contains(word) && !NON_HEAD.contains(word);
    }

    private static boolean looksPluralNoun(String word) {
        if (IRREGULAR_PLURALS.contains(word)) {
            return true;
        }
        return isAlpha(word) && word.length() > 3 && word.endsWith("s") && !word.endsWith("ss")
                && !word.endsWith("us") && !word.endsWith("is") && !FUNCTION_WORDS.contains(word)
                && !SKIPPED_ADVERBS.contains(word);
    }

    private static String at(List<String> lower, int i) {
        return i >= 0 && i < lower.size() ? lower.get(i) : null;
    }

    private static boolean isAlpha(String word) {
        return !word.isEmpty() && word.chars().allMatch(Character::isLetter);
    }

    private static boolean isDigits(String word) {
        return !word.isEmpty() && word.chars().allMatch(Character::isDigit);
    }

    /** A set that answers {@code false} for {@code null}, unlike {@link Set#of}. */
    private static Set<String> set(String... words) {
        return Collections.unmodifiableSet(new HashSet<>(Arrays.asList(words)));
    }

    private static Set<String> objectStarters() {
        Set<String> set = new HashSet<>(DETERMINERS);
        set.removeAll(Set.of("'s", "’s", "first", "last", "next", "most", "all"));
        set.addAll(Set.of("me", "him", "them", "us", "it", "you"));
        return Collections.unmodifiableSet(set);
    }

    private static Set<String> functionWords() {
        Set<String> set = new HashSet<>();
        set.addAll(DETERMINERS);
        set.addAll(NUMBERS);
        set.addAll(PREPOSITIONS);
        set.addAll(MODALS);
        set.addAll(HAVE);
        set.addAll(BE);
        set.addAll(SUBJECT_PRONOUNS);
        set.addAll(Set.of("and", "or", "but", "to", "not", "when", "if", "than", "then", "as", "that", "which", "who"));
        return Collections.unmodifiableSet(set);
    }
}
