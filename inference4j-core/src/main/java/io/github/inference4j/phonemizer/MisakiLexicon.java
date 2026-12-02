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

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Word-level English G2P from misaki's lexicons: gold, then silver lookup; homograph readings chosen by
 * part-of-speech tag; capitalization stress; special cases ("a", "an", "am", "I", "by", "to", "in", "the", "vs",
 * "used", symbols); context from the next word (vowel or not, "to"); the {@code -s}, {@code -ed} and {@code -ing}
 * rules for inflected forms missing from the lexicons; letter-by-letter reading of acronyms; and number reading.
 *
 * <p>Ported from misaki (https://github.com/hexgrad/misaki, {@code misaki/en.py}, class {@code Lexicon}, version
 * 0.9.4), Apache-2.0. The structure and names follow the Python code so that upstream changes are easy to diff;
 * Python string semantics ({@code isalpha}, {@code capitalize}, {@code strip}) are reproduced where they matter.
 * Only the US lexicon is supported.
 *
 * <p>Immutable after construction and thread-safe.
 */
final class MisakiLexicon {

    /** Phonemes and misaki's rating of them (5 user, 4 gold or rule, 3 silver or rule, 2 fallback). */
    record Phonemes(String phonemes, Integer rating) {
        static final Phonemes NONE = new Phonemes(null, null);

        boolean found() {
            return phonemes != null;
        }
    }

    /** What the next word tells about this one: whether it starts with a vowel, and whether it is "to". */
    record Context(Boolean futureVowel, boolean futureTo) {
        static final Context START = new Context(null, false);
    }

    static final char PRIMARY_STRESS = 'ˈ';
    static final char SECONDARY_STRESS = 'ˌ';
    static final String STRESSES = "ˌˈ";
    static final String VOWELS = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
    static final String CONSONANTS = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
    private static final String US_TAUS = "AIOWYiuæɑəɛɪɹʊʌ";
    private static final String DIPHTHONGS = "AIOQWYʤʧ";

    static final Map<String, String[]> CURRENCIES = Map.of(
            "$", new String[]{"dollar", "cent"},
            "£", new String[]{"pound", "pence"},
            "€", new String[]{"euro", "cent"});
    private static final Set<String> ORDINALS = Set.of("st", "nd", "rd", "th");
    private static final Map<String, String> ADD_SYMBOLS = Map.of(".", "dot", "/", "slash");
    private static final Map<String, String> SYMBOLS = Map.of("%", "percent", "&", "and", "+", "plus", "@", "at");
    private static final double[] CAP_STRESSES = {0.5, 2};

    private static final Pattern VS = Pattern.compile("(?i)vs\\.?");
    private static final Pattern DOUBLED_ING = Pattern.compile("([bcdgklmnprstvxz])\\1ing$|cking$");
    private static final Pattern NUMBER_SUFFIX = Pattern.compile("[a-z']+$");
    private static final Pattern NON_LETTERS = Pattern.compile("[^a-z]+");
    private static final Pattern ASCII_DIGITS = Pattern.compile("[0-9]+");

    private final Map<String, Object> golds;
    private final Map<String, String> silvers;
    private final Set<String> homographs;

    /**
     * @param golds   the gold lexicon: word to phonemes ({@link String}) or to readings by tag ({@link Map} with a
     *                {@code DEFAULT} key; values may be {@code null})
     * @param silvers the silver lexicon
     * @param user    user entries, which take precedence over both lexicons
     */
    MisakiLexicon(Map<String, Object> golds, Map<String, String> silvers, Map<String, String> user) {
        Map<String, Object> grownGolds = growDictionary(golds);
        Map<String, Object> grownUser = growDictionary(new HashMap<>(user));
        grownGolds.putAll(grownUser);
        this.golds = Collections.unmodifiableMap(grownGolds);
        Map<String, Object> grownSilvers = growDictionary(new HashMap<>(silvers));
        Map<String, String> silverStrings = new HashMap<>(grownSilvers.size() * 2);
        grownSilvers.forEach((k, v) -> silverStrings.put(k, (String) v));
        this.silvers = Collections.unmodifiableMap(silverStrings);
        Set<String> words = new HashSet<>();
        golds.forEach((k, v) -> {
            // capitalized and all-caps entries ("AM", "BA") are acronym readings, not homographs
            if (v instanceof Map<?, ?> readings && k.equals(lower(k)) && isPosHomograph(readings)) {
                words.add(k);
            }
        });
        this.homographs = Collections.unmodifiableSet(words);
    }

    /** The lowercase gold words whose readings depend on their part of speech. */
    Set<String> homographs() {
        return homographs;
    }

    /** Readings that differ once the stress-only {@code None} key (end of phrase) is left out. */
    private static boolean isPosHomograph(Map<?, ?> readings) {
        Set<Object> distinct = new HashSet<>();
        readings.forEach((k, v) -> {
            if (!"None".equals(k)) {
                distinct.add(v);
            }
        });
        return distinct.size() > 1;
    }

    /** Adds the capitalized form of lowercase entries and the lowercase form of capitalized ones. */
    static <V> Map<String, Object> growDictionary(Map<String, V> d) {
        Map<String, Object> e = new HashMap<>(d.size() * 3);
        for (Map.Entry<String, V> entry : d.entrySet()) {
            String k = entry.getKey();
            if (k.codePointCount(0, k.length()) < 2) {
                continue;
            }
            if (k.equals(lower(k))) {
                String capitalized = capitalize(k);
                if (!k.equals(capitalized)) {
                    e.put(capitalized, entry.getValue());
                }
            } else if (k.equals(capitalize(lower(k)))) {
                e.put(lower(k), entry.getValue());
            }
        }
        e.putAll(d);
        return e;
    }

    // --- stress -------------------------------------------------------------------------------------------------

    static int stressWeight(String ps) {
        if (ps == null) {
            return 0;
        }
        int weight = 0;
        for (int i = 0; i < ps.length(); i++) {
            weight += DIPHTHONGS.indexOf(ps.charAt(i)) >= 0 ? 2 : 1;
        }
        return weight;
    }

    /** Moves each stress mark to just before the next vowel. */
    private static String restress(String ps) {
        int n = ps.length();
        double[] positions = new double[n];
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            positions[i] = i;
            order[i] = i;
            if (STRESSES.indexOf(ps.charAt(i)) >= 0) {
                for (int j = i; j < n; j++) {
                    if (VOWELS.indexOf(ps.charAt(j)) >= 0) {
                        positions[i] = j - 0.5;
                        break;
                    }
                }
            }
        }
        Arrays.sort(order, (a, b) -> {
            int c = Double.compare(positions[a], positions[b]);
            return c != 0 ? c : Character.compare(ps.charAt(a), ps.charAt(b));
        });
        StringBuilder out = new StringBuilder(n);
        for (Integer i : order) {
            out.append(ps.charAt(i));
        }
        return out.toString();
    }

    private static boolean hasStress(String ps) {
        return ps.indexOf(PRIMARY_STRESS) >= 0 || ps.indexOf(SECONDARY_STRESS) >= 0;
    }

    private static boolean hasVowel(String ps) {
        for (int i = 0; i < ps.length(); i++) {
            if (VOWELS.indexOf(ps.charAt(i)) >= 0) {
                return true;
            }
        }
        return false;
    }

    /**
     * Applies a stress level: below -1 removes all stress, -1 (or 0 and -0.5 when primary stress is present)
     * demotes to secondary, 0 to 1 adds secondary stress to unstressed words, 1 and up promotes secondary to
     * primary, above 1 adds primary stress to unstressed words.
     */
    static String applyStress(String ps, Double stress) {
        if (stress == null || ps == null) {
            return ps;
        }
        double s = stress;
        if (s < -1) {
            return ps.replace(String.valueOf(PRIMARY_STRESS), "").replace(String.valueOf(SECONDARY_STRESS), "");
        } else if (s == -1 || ((s == 0 || s == -0.5) && ps.indexOf(PRIMARY_STRESS) >= 0)) {
            return ps.replace(String.valueOf(SECONDARY_STRESS), "")
                    .replace(PRIMARY_STRESS, SECONDARY_STRESS);
        } else if ((s == 0 || s == 0.5 || s == 1) && !hasStress(ps)) {
            if (!hasVowel(ps)) {
                return ps;
            }
            return restress(SECONDARY_STRESS + ps);
        } else if (s >= 1 && ps.indexOf(PRIMARY_STRESS) < 0 && ps.indexOf(SECONDARY_STRESS) >= 0) {
            return ps.replace(SECONDARY_STRESS, PRIMARY_STRESS);
        } else if (s > 1 && !hasStress(ps)) {
            if (!hasVowel(ps)) {
                return ps;
            }
            return restress(PRIMARY_STRESS + ps);
        }
        return ps;
    }

    // --- lookup -------------------------------------------------------------------------------------------------

    /** Reads a word letter by letter ("NASA" as N-A-S-A), primary stress on the last letter. */
    Phonemes getNNP(String word) {
        StringBuilder ps = new StringBuilder();
        for (int i = 0; i < word.length(); ) {
            int cp = word.codePointAt(i);
            i += Character.charCount(cp);
            if (!Character.isLetter(cp)) {
                continue;
            }
            Object letter = golds.get(upper(new String(Character.toChars(cp))));
            if (!(letter instanceof String s)) {
                return Phonemes.NONE;
            }
            ps.append(s);
        }
        String stressed = applyStress(ps.toString(), 0.0);
        int last = stressed.lastIndexOf(SECONDARY_STRESS);
        if (last >= 0) {
            stressed = stressed.substring(0, last) + PRIMARY_STRESS + stressed.substring(last + 1);
        }
        return new Phonemes(stressed, 3);
    }

    Phonemes getSpecialCase(String word, String tag, Double stress, Context ctx) {
        if ("ADD".equals(tag) && ADD_SYMBOLS.containsKey(word)) {
            return lookup(ADD_SYMBOLS.get(word), null, -0.5, ctx);
        } else if (SYMBOLS.containsKey(word)) {
            return lookup(SYMBOLS.get(word), null, null, ctx);
        } else if (strip(word, '.').contains(".") && isAlpha(word.replace(".", ""))
                && longestPart(word) < 3) {
            return getNNP(word);
        } else if (word.equals("a") || word.equals("A")) {
            return new Phonemes("DT".equals(tag) ? "ɐ" : "ˈA", 4);
        } else if (word.equals("am") || word.equals("Am") || word.equals("AM")) {
            if (tag != null && tag.startsWith("NN")) {
                return getNNP(word);
            } else if (ctx.futureVowel() == null || !word.equals("am") || (stress != null && stress > 0)) {
                return new Phonemes((String) golds.get("am"), 4);
            }
            return new Phonemes("ɐm", 4);
        } else if (word.equals("an") || word.equals("An") || word.equals("AN")) {
            if (word.equals("AN") && tag != null && tag.startsWith("NN")) {
                return getNNP(word);
            }
            return new Phonemes("ɐn", 4);
        } else if (word.equals("I") && "PRP".equals(tag)) {
            return new Phonemes(SECONDARY_STRESS + "I", 4);
        } else if ((word.equals("by") || word.equals("By") || word.equals("BY"))
                && "ADV".equals(parentTag(tag))) {
            return new Phonemes("bˈI", 4);
        } else if (word.equals("to") || word.equals("To") || (word.equals("TO") && ("TO".equals(tag)
                || "IN".equals(tag)))) {
            String ps;
            if (ctx.futureVowel() == null) {
                ps = (String) golds.get("to");
            } else {
                ps = ctx.futureVowel() ? "tʊ" : "tə";
            }
            return new Phonemes(ps, 4);
        } else if (word.equals("in") || word.equals("In") || (word.equals("IN") && !"NNP".equals(tag))) {
            String mark = ctx.futureVowel() == null || !"IN".equals(tag) ? String.valueOf(PRIMARY_STRESS) : "";
            return new Phonemes(mark + "ɪn", 4);
        } else if (word.equals("the") || word.equals("The") || (word.equals("THE") && "DT".equals(tag))) {
            return new Phonemes(Boolean.TRUE.equals(ctx.futureVowel()) ? "ði" : "ðə", 4);
        } else if ("IN".equals(tag) && VS.matcher(word).matches()) {
            return lookup("versus", null, null, ctx);
        } else if (word.equals("used") || word.equals("Used") || word.equals("USED")) {
            @SuppressWarnings("unchecked")
            Map<String, String> used = (Map<String, String>) golds.get("used");
            if (("VBD".equals(tag) || "JJ".equals(tag)) && ctx.futureTo()) {
                return new Phonemes(used.get("VBD"), 4);
            }
            return new Phonemes(used.get("DEFAULT"), 4);
        }
        return Phonemes.NONE;
    }

    static String parentTag(String tag) {
        if (tag == null) {
            return null;
        } else if (tag.startsWith("VB")) {
            return "VERB";
        } else if (tag.startsWith("NN")) {
            return "NOUN";
        } else if (tag.startsWith("ADV") || tag.startsWith("RB")) {
            return "ADV";
        } else if (tag.startsWith("ADJ") || tag.startsWith("JJ")) {
            return "ADJ";
        }
        return tag;
    }

    boolean isKnown(String word, String tag) {
        if (golds.containsKey(word) || SYMBOLS.containsKey(word) || silvers.containsKey(word)) {
            return true;
        } else if (!isAlpha(word) || !isLexiconChars(word)) {
            return false;
        } else if (word.length() == 1) {
            return true;
        } else if (word.equals(upper(word)) && golds.containsKey(lower(word))) {
            return true;
        }
        String rest = word.substring(1);
        return rest.equals(upper(rest));
    }

    Phonemes lookup(String word, String tag, Double stress, Context ctx) {
        Boolean isNNP = null;
        if (word.equals(upper(word)) && !golds.containsKey(word)) {
            word = lower(word);
            isNNP = "NNP".equals(tag);
        }
        Object ps = golds.get(word);
        int rating = 4;
        if (ps == null && !Boolean.TRUE.equals(isNNP)) {
            ps = silvers.get(word);
            rating = 3;
        }
        if (ps instanceof Map<?, ?> readings) {
            String key = tag;
            if (ctx != null && ctx.futureVowel() == null && readings.containsKey("None")) {
                key = "None";
            } else if (key == null || !readings.containsKey(key)) {
                key = parentTag(key);
            }
            ps = key != null && readings.containsKey(key) ? readings.get(key) : readings.get("DEFAULT");
        }
        String phonemes = (String) ps;
        if (phonemes == null || (Boolean.TRUE.equals(isNNP) && phonemes.indexOf(PRIMARY_STRESS) < 0)) {
            Phonemes nnp = getNNP(word);
            if (nnp.found()) {
                return nnp;
            }
            return Phonemes.NONE;
        }
        return new Phonemes(applyStress(phonemes, stress), rating);
    }

    private static String suffixS(String stem) {
        if (stem == null || stem.isEmpty()) {
            return null;
        }
        char last = stem.charAt(stem.length() - 1);
        if ("ptkfθ".indexOf(last) >= 0) {
            return stem + "s";
        } else if ("szʃʒʧʤ".indexOf(last) >= 0) {
            return stem + "ᵻz";
        }
        return stem + "z";
    }

    Phonemes stemS(String word, String tag, Double stress, Context ctx) {
        int n = word.length();
        if (n < 3 || !word.endsWith("s")) {
            return Phonemes.NONE;
        }
        String stem;
        if (!word.endsWith("ss") && isKnown(word.substring(0, n - 1), tag)) {
            stem = word.substring(0, n - 1);
        } else if ((word.endsWith("'s") || (n > 4 && word.endsWith("es") && !word.endsWith("ies")))
                && isKnown(word.substring(0, n - 2), tag)) {
            stem = word.substring(0, n - 2);
        } else if (n > 4 && word.endsWith("ies") && isKnown(word.substring(0, n - 3) + "y", tag)) {
            stem = word.substring(0, n - 3) + "y";
        } else {
            return Phonemes.NONE;
        }
        Phonemes looked = lookup(stem, tag, stress, ctx);
        return new Phonemes(suffixS(looked.phonemes()), looked.rating());
    }

    private static String suffixEd(String stem) {
        if (stem == null || stem.isEmpty()) {
            return null;
        }
        char last = stem.charAt(stem.length() - 1);
        if ("pkfθʃsʧ".indexOf(last) >= 0) {
            return stem + "t";
        } else if (last == 'd') {
            return stem + "ᵻd";
        } else if (last != 't') {
            return stem + "d";
        } else if (stem.length() < 2) {
            return stem + "ɪd";
        } else if (US_TAUS.indexOf(stem.charAt(stem.length() - 2)) >= 0) {
            return stem.substring(0, stem.length() - 1) + "ɾᵻd";
        }
        return stem + "ᵻd";
    }

    Phonemes stemEd(String word, String tag, Double stress, Context ctx) {
        int n = word.length();
        if (n < 4 || !word.endsWith("d")) {
            return Phonemes.NONE;
        }
        String stem;
        if (!word.endsWith("dd") && isKnown(word.substring(0, n - 1), tag)) {
            stem = word.substring(0, n - 1);
        } else if (n > 4 && word.endsWith("ed") && !word.endsWith("eed") && isKnown(word.substring(0, n - 2), tag)) {
            stem = word.substring(0, n - 2);
        } else {
            return Phonemes.NONE;
        }
        Phonemes looked = lookup(stem, tag, stress, ctx);
        return new Phonemes(suffixEd(looked.phonemes()), looked.rating());
    }

    private static String suffixIng(String stem) {
        if (stem == null || stem.isEmpty()) {
            return null;
        }
        int n = stem.length();
        if (n > 1 && stem.charAt(n - 1) == 't' && US_TAUS.indexOf(stem.charAt(n - 2)) >= 0) {
            return stem.substring(0, n - 1) + "ɾɪŋ";
        }
        return stem + "ɪŋ";
    }

    Phonemes stemIng(String word, String tag, Double stress, Context ctx) {
        int n = word.length();
        if (n < 5 || !word.endsWith("ing")) {
            return Phonemes.NONE;
        }
        String stem;
        if (n > 5 && isKnown(word.substring(0, n - 3), tag)) {
            stem = word.substring(0, n - 3);
        } else if (isKnown(word.substring(0, n - 3) + "e", tag)) {
            stem = word.substring(0, n - 3) + "e";
        } else if (n > 5 && DOUBLED_ING.matcher(word).find() && isKnown(word.substring(0, n - 4), tag)) {
            stem = word.substring(0, n - 4);
        } else {
            return Phonemes.NONE;
        }
        Phonemes looked = lookup(stem, tag, stress, ctx);
        return new Phonemes(suffixIng(looked.phonemes()), looked.rating());
    }

    Phonemes getWord(String word, String tag, Double stress, Context ctx) {
        Phonemes special = getSpecialCase(word, tag, stress, ctx);
        if (special.found()) {
            return special;
        }
        String wl = lower(word);
        if (word.length() > 1 && isAlpha(word.replace("'", "")) && !word.equals(lower(word))
                && (!"NNP".equals(tag) || word.length() > 7)
                && !golds.containsKey(word) && !silvers.containsKey(word)
                && (word.equals(upper(word)) || word.substring(1).equals(lower(word.substring(1))))
                && (golds.containsKey(wl) || silvers.containsKey(wl)
                    || nonEmpty(stemS(wl, tag, stress, ctx)) || nonEmpty(stemEd(wl, tag, stress, ctx))
                    || nonEmpty(stemIng(wl, tag, stress, ctx)))) {
            word = wl;
        }
        if (isKnown(word, tag)) {
            return lookup(word, tag, stress, ctx);
        } else if (word.endsWith("s'") && isKnown(word.substring(0, word.length() - 2) + "'s", tag)) {
            return lookup(word.substring(0, word.length() - 2) + "'s", tag, stress, ctx);
        } else if (word.endsWith("'") && isKnown(word.substring(0, word.length() - 1), tag)) {
            return lookup(word.substring(0, word.length() - 1), tag, stress, ctx);
        }
        Phonemes s = stemS(word, tag, stress, ctx);
        if (s.found()) {
            return s;
        }
        Phonemes ed = stemEd(word, tag, stress, ctx);
        if (ed.found()) {
            return ed;
        }
        Phonemes ing = stemIng(word, tag, stress == null ? 0.5 : stress, ctx);
        if (ing.found()) {
            return ing;
        }
        return Phonemes.NONE;
    }

    private static boolean nonEmpty(Phonemes p) {
        return p.phonemes() != null && !p.phonemes().isEmpty();
    }

    // --- numbers ------------------------------------------------------------------------------------------------

    static boolean isCurrency(String word) {
        if (!word.contains(".")) {
            return true;
        } else if (word.chars().filter(c -> c == '.').count() > 1) {
            return false;
        }
        String cents = word.split("\\.", -1)[1];
        // misaki also accepts set(cents) == {0}, which compares characters with an integer and never holds
        return cents.length() < 3;
    }

    Phonemes getNumber(String word, String currency, boolean isHead, String numFlags) {
        Matcher suffixMatch = NUMBER_SUFFIX.matcher(word);
        String suffix = suffixMatch.find() ? suffixMatch.group() : null;
        if (suffix != null) {
            word = word.substring(0, word.length() - suffix.length());
        }
        List<Phonemes> result = new ArrayList<>();
        if (word.startsWith("-")) {
            result.add(lookup("minus", null, null, null));
            word = word.substring(1);
        }
        if (isDigit(word) && suffix != null && ORDINALS.contains(suffix)) {
            extendNum(result, NumberWords.ordinal(Long.parseLong(word)), true, true, numFlags);
        } else if (result.isEmpty() && word.length() == 4 && (currency == null || !CURRENCIES.containsKey(currency))
                && isDigit(word)) {
            extendNum(result, NumberWords.year(Long.parseLong(word)), true, true, numFlags);
        } else if (!isHead && !word.contains(".")) {
            String num = word.replace(",", "");
            if (num.isEmpty()) {
                return Phonemes.NONE;
            }
            if (num.charAt(0) == '0' || num.length() > 3) {
                for (char c : num.toCharArray()) {
                    extendNum(result, String.valueOf(c), false, false, numFlags);
                }
            } else if (num.length() == 3 && !num.endsWith("00")) {
                extendNum(result, num.substring(0, 1), true, false, numFlags);
                if (num.charAt(1) == '0') {
                    result.add(lookup("O", null, -2.0, null));
                    extendNum(result, num.substring(2, 3), false, false, numFlags);
                } else {
                    extendNum(result, num.substring(1), false, false, numFlags);
                }
            } else {
                extendNum(result, num, true, false, numFlags);
            }
        } else if (word.chars().filter(c -> c == '.').count() > 1 || !isHead) {
            boolean first = true;
            for (String num : word.replace(",", "").split("\\.", -1)) {
                if (num.isEmpty()) {
                    // nothing to read
                } else if (num.charAt(0) == '0' || (num.length() != 2 && num.substring(1).chars()
                        .anyMatch(c -> c != '0'))) {
                    for (char c : num.toCharArray()) {
                        extendNum(result, String.valueOf(c), false, false, numFlags);
                    }
                } else {
                    extendNum(result, num, first, false, numFlags);
                }
                first = false;
            }
        } else if (currency != null && CURRENCIES.containsKey(currency) && isCurrency(word)) {
            String[] units = CURRENCIES.get(currency);
            String[] parts = word.replace(",", "").split("\\.", -1);
            List<long[]> amounts = new ArrayList<>();
            List<String> amountUnits = new ArrayList<>();
            for (int i = 0; i < Math.min(parts.length, units.length); i++) {
                amounts.add(new long[]{parts[i].isEmpty() ? 0 : Long.parseLong(parts[i])});
                amountUnits.add(units[i]);
            }
            if (amounts.size() > 1) {
                if (amounts.get(1)[0] == 0) {
                    amounts = amounts.subList(0, 1);
                    amountUnits = amountUnits.subList(0, 1);
                } else if (amounts.get(0)[0] == 0) {
                    amounts = amounts.subList(1, 2);
                    amountUnits = amountUnits.subList(1, 2);
                }
            }
            for (int i = 0; i < amounts.size(); i++) {
                long num = amounts.get(i)[0];
                String unit = amountUnits.get(i);
                if (i > 0) {
                    result.add(lookup("and", null, null, null));
                }
                extendNum(result, Long.toString(num), i == 0, false, numFlags);
                result.add(Math.abs(num) != 1 && !unit.equals("pence")
                        ? stemS(unit + "s", null, null, null)
                        : lookup(unit, null, null, null));
            }
        } else {
            String words;
            if (isDigit(word)) {
                words = NumberWords.cardinal(Long.parseLong(word));
            } else if (!word.contains(".")) {
                long value = Long.parseLong(word.replace(",", ""));
                words = suffix != null && ORDINALS.contains(suffix)
                        ? NumberWords.ordinal(value) : NumberWords.cardinal(value);
            } else {
                String plain = word.replace(",", "");
                if (plain.charAt(0) == '.') {
                    StringBuilder b = new StringBuilder("point");
                    for (char c : plain.substring(1).toCharArray()) {
                        b.append(' ').append(NumberWords.cardinal(c - '0'));
                    }
                    words = b.toString();
                } else {
                    words = NumberWords.decimal(plain);
                }
            }
            extendNum(result, words, true, true, numFlags);
        }
        if (result.isEmpty()) {
            return Phonemes.NONE;
        }
        StringBuilder joined = new StringBuilder();
        int rating = Integer.MAX_VALUE;
        for (int i = 0; i < result.size(); i++) {
            Phonemes p = result.get(i);
            if (p.phonemes() == null) {
                return Phonemes.NONE;
            }
            if (i > 0) {
                joined.append(' ');
            }
            joined.append(p.phonemes());
            if (p.rating() != null) {
                rating = Math.min(rating, p.rating());
            }
        }
        String ps = joined.toString();
        Integer finalRating = rating == Integer.MAX_VALUE ? null : rating;
        if ("s".equals(suffix) || "'s".equals(suffix)) {
            return new Phonemes(suffixS(ps), finalRating);
        } else if ("ed".equals(suffix) || "'d".equals(suffix)) {
            return new Phonemes(suffixEd(ps), finalRating);
        } else if ("ing".equals(suffix)) {
            return new Phonemes(suffixIng(ps), finalRating);
        }
        return new Phonemes(ps, finalRating);
    }

    /**
     * Appends the phonemes of a number: {@code num} is digits, or words already when {@code escape}. Flags: "a"
     * reads a leading "one" as "a", "&" keeps "and", "n" appends "and" to the previous word as {@code ən}.
     */
    private void extendNum(List<Phonemes> result, String num, boolean first, boolean escape, String numFlags) {
        String text = escape ? num : NumberWords.cardinal(Long.parseLong(num));
        String[] splits = NON_LETTERS.split(text, -1);
        for (int i = 0; i < splits.length; i++) {
            String w = splits[i];
            if (!w.equals("and") || numFlags.contains("&")) {
                if (first && i == 0 && splits.length > 1 && w.equals("one") && numFlags.contains("a")) {
                    result.add(new Phonemes("ə", 4));
                } else {
                    result.add(lookup(w, null, w.equals("point") ? -2.0 : null, null));
                }
            } else if (numFlags.contains("n") && !result.isEmpty()) {
                Phonemes last = result.get(result.size() - 1);
                result.set(result.size() - 1, new Phonemes(last.phonemes() + "ən", last.rating()));
            }
        }
    }

    String appendCurrency(String ps, String currency) {
        if (currency == null || currency.isEmpty()) {
            return ps;
        }
        String[] units = CURRENCIES.get(currency);
        String word = units != null ? stemS(units[0] + "s", null, null, null).phonemes() : null;
        return word != null ? ps + " " + word : ps;
    }

    static boolean isNumber(String word, boolean isHead) {
        if (word.chars().noneMatch(c -> c >= '0' && c <= '9')) {
            return false;
        }
        for (String suffix : new String[]{"ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"}) {
            if (word.endsWith(suffix)) {
                word = word.substring(0, word.length() - suffix.length());
                break;
            }
        }
        for (int i = 0; i < word.length(); i++) {
            char c = word.charAt(i);
            if (!((c >= '0' && c <= '9') || c == ',' || c == '.' || (isHead && i == 0 && c == '-'))) {
                return false;
            }
        }
        return true;
    }

    /** misaki's {@code Lexicon.__call__}: the phonemes of one token, or {@link Phonemes#NONE}. */
    Phonemes apply(MisakiG2P.MToken tk, Context ctx) {
        String word = (tk.alias != null ? tk.alias : tk.text).replace('‘', '\'').replace('’', '\'');
        word = Normalizer.normalize(word, Normalizer.Form.NFKC);
        word = numericIfNeeded(word);
        Double stress = word.equals(lower(word)) ? null : CAP_STRESSES[word.equals(upper(word)) ? 1 : 0];
        Phonemes found = getWord(word, tk.tag, stress, ctx);
        if (found.found()) {
            return new Phonemes(applyStress(appendCurrency(found.phonemes(), tk.currency), tk.stress),
                    found.rating());
        } else if (isNumber(word, tk.isHead)) {
            Phonemes number;
            try {
                number = getNumber(word, tk.currency, tk.isHead, tk.numFlags);
            } catch (NumberFormatException | ArithmeticException | StringIndexOutOfBoundsException e) {
                // misaki fails on such input too (numbers beyond its range, stray separators)
                return Phonemes.NONE;
            }
            return new Phonemes(applyStress(number.phonemes(), tk.stress), number.rating());
        }
        return Phonemes.NONE;
    }

    private static String numericIfNeeded(String word) {
        StringBuilder out = new StringBuilder(word.length());
        for (int i = 0; i < word.length(); ) {
            int cp = word.codePointAt(i);
            i += Character.charCount(cp);
            if (Character.isDigit(cp)) {
                out.append(Character.digit(cp, 10));
            } else {
                out.appendCodePoint(cp);
            }
        }
        return out.toString();
    }

    // --- Python string semantics --------------------------------------------------------------------------------

    static String lower(String s) {
        return s.toLowerCase(Locale.ROOT);
    }

    static String upper(String s) {
        return s.toUpperCase(Locale.ROOT);
    }

    /** Python's {@code str.capitalize}: first character in title case, the rest in lower case. */
    static String capitalize(String s) {
        if (s.isEmpty()) {
            return s;
        }
        int first = s.codePointAt(0);
        int width = Character.charCount(first);
        return new String(Character.toChars(Character.toTitleCase(first))) + lower(s.substring(width));
    }

    /** Python's {@code str.isalpha}: non-empty and letters only. */
    static boolean isAlpha(String s) {
        return !s.isEmpty() && s.codePoints().allMatch(Character::isLetter);
    }

    static boolean isDigit(String s) {
        return ASCII_DIGITS.matcher(s).matches();
    }

    private static boolean isLexiconChars(String word) {
        for (int i = 0; i < word.length(); i++) {
            char c = word.charAt(i);
            boolean ok = c == '\'' || c == '-' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    private static String strip(String s, char c) {
        int start = 0;
        int end = s.length();
        while (start < end && s.charAt(start) == c) {
            start++;
        }
        while (end > start && s.charAt(end - 1) == c) {
            end--;
        }
        return s.substring(start, end);
    }

    private static int longestPart(String word) {
        int longest = 0;
        for (String part : word.split("\\.", -1)) {
            longest = Math.max(longest, part.length());
        }
        return longest;
    }

    /** The sorted distinct characters of the given flag strings. */
    static String mergeFlags(List<String> flags) {
        TreeSet<Character> chars = new TreeSet<>();
        for (String f : flags) {
            for (char c : f.toCharArray()) {
                chars.add(c);
            }
        }
        StringBuilder out = new StringBuilder();
        chars.forEach(out::append);
        return out.toString();
    }
}
