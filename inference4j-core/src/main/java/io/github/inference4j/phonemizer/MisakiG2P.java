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

import io.github.inference4j.phonemizer.MisakiLexicon.Context;
import io.github.inference4j.phonemizer.MisakiLexicon.Phonemes;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Sentence-level English G2P over {@link MisakiLexicon}: splits tokens into subtokens, groups the pieces of a
 * written word ("well-known", "can't"), reads punctuation, walks the tokens right to left so each word sees the
 * next one, tries the longest lexicon match inside a group, calls the fallback for what the lexicon cannot say, and
 * balances stress inside compounds.
 *
 * <p>Ported from misaki (https://github.com/hexgrad/misaki, {@code misaki/en.py}, class {@code G2P} and the
 * module-level helpers, version 0.9.4), Apache-2.0. spaCy is replaced by {@link EnglishTokenizer} and a
 * {@link PosTagger}; markdown-style inline phoneme overrides ({@code [word](/phonemes/)}) are not supported.
 *
 * <p>Thread-safe: per-call state lives in the token lists.
 */
final class MisakiG2P {

    /** misaki's {@code MToken}: a token and what the pipeline learned about it. */
    static final class MToken {
        String text;
        String tag;
        String whitespace;
        String phonemes;
        Integer rating;
        boolean isHead = true;
        String alias;
        Double stress;
        String currency;
        String numFlags = "";
        boolean prespace;
        PhonemeSource source;

        MToken(String text, String tag, String whitespace) {
            this.text = text;
            this.tag = tag;
            this.whitespace = whitespace;
        }

        MToken copyAs(String newText) {
            MToken copy = new MToken(newText, tag, "");
            copy.phonemes = phonemes;
            copy.numFlags = numFlags;
            copy.stress = stress;
            return copy;
        }
    }

    /** What the fallback said about a word, and where it came from. */
    record FallbackResult(String phonemes, PhonemeSource source) {
    }

    private static final Pattern SUBTOKEN = Pattern.compile(
            "^['‘’]+|\\p{Lu}(?=\\p{Lu}\\p{Ll})|(?:^-)?(?:\\d?[,.]?\\d)+|[-_]+|['‘’]{2,}"
                    + "|\\p{L}*?(?:['‘’]\\p{L})*?\\p{Ll}(?=\\p{Lu})|\\p{L}+(?:['‘’]\\p{L})*|[^-_\\p{L}'‘’\\d]|['‘’]+$",
            Pattern.UNICODE_CHARACTER_CLASS);

    private static final String SUBTOKEN_JUNKS = "',-._‘’/";
    private static final String PUNCTS = ";:,.!?—…\"“”";
    private static final String NON_QUOTE_PUNCTS = ";:,.!?—…";
    private static final Set<String> PUNCT_TAGS = Set.of(".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$",
            "#", "NFP");
    private static final Map<String, String> PUNCT_TAG_PHONEMES = Map.of(
            "-LRB-", "(", "-RRB-", ")", "``", "“", "\"\"", "”", "''", "”");

    private final MisakiLexicon lexicon;
    private final Function<MToken, FallbackResult> fallback;

    /**
     * @param lexicon  the word-level lexicon
     * @param fallback says the words the lexicon cannot, or returns {@code null}; {@code null} for none
     */
    MisakiG2P(MisakiLexicon lexicon, Function<MToken, FallbackResult> fallback) {
        this.lexicon = lexicon;
        this.fallback = fallback;
    }

    static List<String> subtokenize(String word) {
        List<String> pieces = new ArrayList<>();
        Matcher m = SUBTOKEN.matcher(word);
        while (m.find()) {
            pieces.add(m.group());
        }
        return pieces;
    }

    /**
     * Phonemizes tagged tokens.
     *
     * @param tokens the tokens with their trailing whitespace
     * @param tags   one tag per token, {@code null} where there is none
     * @return the merged tokens with their phonemes ({@code null} for what nothing could say)
     */
    List<MToken> phonemize(List<EnglishTokenizer.Token> tokens, List<String> tags) {
        List<MToken> mtokens = new ArrayList<>(tokens.size());
        for (int i = 0; i < tokens.size(); i++) {
            EnglishTokenizer.Token t = tokens.get(i);
            mtokens.add(new MToken(t.text(), tags.get(i), t.whitespace()));
        }
        List<Object> words = retokenize(mtokens);
        Context ctx = Context.START;
        for (int i = words.size() - 1; i >= 0; i--) {
            Object item = words.get(i);
            if (item instanceof MToken w) {
                if (w.phonemes == null) {
                    setPhonemes(w, lexicon.apply(w, ctx), PhonemeSource.LEXICON);
                }
                if (w.phonemes == null && fallback != null) {
                    FallbackResult said = fallback.apply(w);
                    if (said != null) {
                        w.phonemes = said.phonemes();
                        w.rating = 2;
                        w.source = said.source();
                    }
                }
                ctx = tokenContext(ctx, w.phonemes, w);
                continue;
            }
            @SuppressWarnings("unchecked")
            List<MToken> w = (List<MToken>) item;
            int left = 0;
            int right = w.size();
            boolean shouldFallback = false;
            while (left < right) {
                MToken tk = null;
                if (w.subList(left, right).stream().noneMatch(x -> x.alias != null || x.phonemes != null)) {
                    tk = mergeTokens(w.subList(left, right), null);
                }
                Phonemes ps = tk == null ? Phonemes.NONE : lexicon.apply(tk, ctx);
                if (ps.found()) {
                    w.get(left).phonemes = ps.phonemes();
                    w.get(left).rating = ps.rating();
                    w.get(left).source = PhonemeSource.LEXICON;
                    for (MToken x : w.subList(left + 1, right)) {
                        x.phonemes = "";
                        x.rating = ps.rating();
                        x.source = PhonemeSource.LEXICON;
                    }
                    ctx = tokenContext(ctx, ps.phonemes(), tk);
                    right = left;
                    left = 0;
                } else if (left + 1 < right) {
                    left++;
                } else {
                    right--;
                    MToken last = w.get(right);
                    if (last.phonemes == null) {
                        if (allIn(last.text, SUBTOKEN_JUNKS)) {
                            last.phonemes = "";
                            last.rating = 3;
                            last.source = PhonemeSource.PUNCTUATION;
                        } else if (fallback != null) {
                            shouldFallback = true;
                            break;
                        }
                    }
                    left = 0;
                }
            }
            if (shouldFallback) {
                MToken merged = mergeTokens(w, null);
                FallbackResult said = fallback.apply(merged);
                w.get(0).phonemes = said == null ? null : said.phonemes();
                w.get(0).rating = said == null ? null : 2;
                w.get(0).source = said == null ? null : said.source();
                for (int j = 1; j < w.size(); j++) {
                    w.get(j).phonemes = "";
                    w.get(j).rating = w.get(0).rating;
                }
            } else {
                resolveTokens(w);
            }
        }
        List<MToken> result = new ArrayList<>(words.size());
        for (Object item : words) {
            @SuppressWarnings("unchecked")
            MToken tk = item instanceof MToken single ? single : mergeTokens((List<MToken>) item, "");
            if (tk.phonemes != null) {
                tk.phonemes = tk.phonemes.replace('ɾ', 'T').replace('ʔ', 't');
            }
            result.add(tk);
        }
        return result;
    }

    private static void setPhonemes(MToken token, Phonemes ps, PhonemeSource source) {
        token.phonemes = ps.phonemes();
        token.rating = ps.rating();
        if (ps.found()) {
            token.source = source;
        }
    }

    /** The phoneme string of merged tokens: each token's phonemes and whitespace, missing phonemes as empty. */
    static String join(List<MToken> tokens) {
        StringBuilder out = new StringBuilder();
        for (MToken tk : tokens) {
            out.append(tk.phonemes == null ? "" : tk.phonemes).append(tk.whitespace);
        }
        return out.toString();
    }

    /**
     * Merges consecutive tokens into one (misaki's {@code merge_tokens}).
     *
     * @param unk {@code null} to leave the phonemes unset, otherwise the text for tokens without phonemes
     */
    static MToken mergeTokens(List<MToken> tokens, String unk) {
        Set<Double> stresses = new HashSet<>();
        String currency = null;
        Set<Integer> ratings = new HashSet<>();
        boolean noRating = false;
        List<String> flags = new ArrayList<>();
        StringBuilder text = new StringBuilder();
        MToken best = null;
        int bestWeight = -1;
        for (int i = 0; i < tokens.size(); i++) {
            MToken tk = tokens.get(i);
            if (tk.stress != null) {
                stresses.add(tk.stress);
            }
            if (tk.currency != null && (currency == null || tk.currency.compareTo(currency) > 0)) {
                currency = tk.currency;
            }
            if (tk.rating == null) {
                noRating = true;
            } else {
                ratings.add(tk.rating);
            }
            flags.add(tk.numFlags);
            text.append(tk.text);
            if (i < tokens.size() - 1) {
                text.append(tk.whitespace);
            }
            int weight = 0;
            for (int c = 0; c < tk.text.length(); c++) {
                char ch = tk.text.charAt(c);
                weight += ch == Character.toLowerCase(ch) ? 1 : 2;
            }
            if (weight > bestWeight) {
                bestWeight = weight;
                best = tk;
            }
        }
        String phonemes = null;
        PhonemeSource source = null;
        if (unk != null) {
            StringBuilder ps = new StringBuilder();
            for (MToken tk : tokens) {
                if (tk.prespace && !ps.isEmpty() && !Character.isWhitespace(ps.charAt(ps.length() - 1))
                        && tk.phonemes != null && !tk.phonemes.isEmpty()) {
                    ps.append(' ');
                }
                ps.append(tk.phonemes == null ? unk : tk.phonemes);
                if (source == null && tk.source != null) {
                    source = tk.source;
                }
            }
            phonemes = ps.toString();
            if (tokens.stream().allMatch(tk -> tk.phonemes == null)) {
                source = null;
            }
        }
        MToken last = tokens.get(tokens.size() - 1);
        MToken merged = new MToken(text.toString(), best.tag, last.whitespace);
        merged.phonemes = phonemes;
        merged.isHead = tokens.get(0).isHead;
        merged.stress = stresses.size() == 1 ? stresses.iterator().next() : null;
        merged.currency = currency;
        merged.numFlags = MisakiLexicon.mergeFlags(flags);
        merged.prespace = tokens.get(0).prespace;
        merged.rating = noRating || ratings.isEmpty() ? null : ratings.stream().min(Integer::compare).orElse(null);
        merged.source = source;
        return merged;
    }

    /**
     * Splits tokens into subtokens, reads punctuation and currency symbols, and groups the subtokens of one
     * written word. Returns {@link MToken}s and {@code List<MToken>} groups.
     */
    static List<Object> retokenize(List<MToken> tokens) {
        List<Object> words = new ArrayList<>();
        String currency = null;
        for (int i = 0; i < tokens.size(); i++) {
            MToken token = tokens.get(i);
            List<MToken> tks = new ArrayList<>();
            if (token.alias == null && token.phonemes == null) {
                for (String piece : subtokenize(token.text)) {
                    tks.add(token.copyAs(piece));
                }
            } else {
                tks.add(token);
            }
            if (tks.isEmpty()) {
                continue;
            }
            tks.get(tks.size() - 1).whitespace = token.whitespace;
            for (int j = 0; j < tks.size(); j++) {
                MToken tk = tks.get(j);
                if (tk.alias != null || tk.phonemes != null) {
                    // already decided
                } else if ("$".equals(tk.tag) && MisakiLexicon.CURRENCIES.containsKey(tk.text)) {
                    currency = tk.text;
                    tk.phonemes = "";
                    tk.rating = 4;
                    tk.source = PhonemeSource.PUNCTUATION;
                } else if (":".equals(tk.tag) && (tk.text.equals("-") || tk.text.equals("–"))) {
                    tk.phonemes = "—";
                    tk.rating = 3;
                    tk.source = PhonemeSource.PUNCTUATION;
                } else if (tk.tag != null && PUNCT_TAGS.contains(tk.tag) && !allAsciiLetters(tk.text)) {
                    String ps = PUNCT_TAG_PHONEMES.get(tk.tag);
                    if (ps == null) {
                        StringBuilder kept = new StringBuilder();
                        for (char c : tk.text.toCharArray()) {
                            if (PUNCTS.indexOf(c) >= 0) {
                                kept.append(c);
                            }
                        }
                        ps = kept.toString();
                    }
                    tk.phonemes = ps;
                    tk.rating = 4;
                    tk.source = PhonemeSource.PUNCTUATION;
                } else if (currency != null) {
                    if (!"CD".equals(tk.tag)) {
                        currency = null;
                    } else if (j + 1 == tks.size() && (i + 1 == tokens.size() || !"CD".equals(tokens.get(i + 1).tag))) {
                        tk.currency = currency;
                    }
                } else if (j > 0 && j < tks.size() - 1 && tk.text.equals("2")) {
                    String prev = tks.get(j - 1).text;
                    String next = tks.get(j + 1).text;
                    if (MisakiLexicon.isAlpha("" + prev.charAt(prev.length() - 1) + next.charAt(0))) {
                        tk.alias = "to";
                    }
                }
                if (tk.alias != null || tk.phonemes != null) {
                    words.add(tk);
                } else if (!words.isEmpty() && words.get(words.size() - 1) instanceof List<?> group
                        && ((MToken) group.get(group.size() - 1)).whitespace.isEmpty()) {
                    tk.isHead = false;
                    @SuppressWarnings("unchecked")
                    List<MToken> g = (List<MToken>) group;
                    g.add(tk);
                } else {
                    if (tk.whitespace.isEmpty()) {
                        List<MToken> group = new ArrayList<>();
                        group.add(tk);
                        words.add(group);
                    } else {
                        words.add(tk);
                    }
                }
            }
        }
        List<Object> result = new ArrayList<>(words.size());
        for (Object w : words) {
            if (w instanceof List<?> group && group.size() == 1) {
                result.add(group.get(0));
            } else {
                result.add(w);
            }
        }
        return result;
    }

    static Context tokenContext(Context ctx, String ps, MToken token) {
        Boolean vowel = ctx.futureVowel();
        if (ps != null && !ps.isEmpty()) {
            for (int i = 0; i < ps.length(); i++) {
                char c = ps.charAt(i);
                boolean isVowel = MisakiLexicon.VOWELS.indexOf(c) >= 0;
                boolean isConsonant = MisakiLexicon.CONSONANTS.indexOf(c) >= 0;
                boolean isPunct = NON_QUOTE_PUNCTS.indexOf(c) >= 0;
                if (isVowel || isConsonant || isPunct) {
                    vowel = isPunct ? null : isVowel;
                    break;
                }
            }
        }
        boolean futureTo = token.text.equals("to") || token.text.equals("To")
                || (token.text.equals("TO") && ("TO".equals(token.tag) || "IN".equals(token.tag)));
        return new Context(vowel, futureTo);
    }

    /** Marks punctuation and junk inside a group, and evens out stress between the parts of a compound. */
    static void resolveTokens(List<MToken> tokens) {
        StringBuilder textBuilder = new StringBuilder();
        for (int i = 0; i < tokens.size(); i++) {
            textBuilder.append(tokens.get(i).text);
            if (i < tokens.size() - 1) {
                textBuilder.append(tokens.get(i).whitespace);
            }
        }
        String text = textBuilder.toString();
        Set<Integer> kinds = new HashSet<>();
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (SUBTOKEN_JUNKS.indexOf(c) >= 0) {
                continue;
            }
            kinds.add(Character.isLetter(c) ? 0 : (c >= '0' && c <= '9' ? 1 : 2));
        }
        boolean prespace = text.contains(" ") || text.contains("/") || kinds.size() > 1;
        for (int i = 0; i < tokens.size(); i++) {
            MToken tk = tokens.get(i);
            if (tk.phonemes == null) {
                boolean last = i == tokens.size() - 1;
                if (last && tk.text.length() == 1 && NON_QUOTE_PUNCTS.indexOf(tk.text.charAt(0)) >= 0) {
                    tk.phonemes = tk.text;
                    tk.rating = 3;
                    tk.source = PhonemeSource.PUNCTUATION;
                } else if (allIn(tk.text, SUBTOKEN_JUNKS)) {
                    tk.phonemes = "";
                    tk.rating = 3;
                    tk.source = PhonemeSource.PUNCTUATION;
                }
            } else if (i > 0) {
                tk.prespace = prespace;
            }
        }
        if (prespace) {
            return;
        }
        List<int[]> indices = new ArrayList<>(); // {hasPrimary, weight, index}
        for (int i = 0; i < tokens.size(); i++) {
            String ps = tokens.get(i).phonemes;
            if (ps != null && !ps.isEmpty()) {
                indices.add(new int[]{ps.indexOf(MisakiLexicon.PRIMARY_STRESS) >= 0 ? 1 : 0,
                        MisakiLexicon.stressWeight(ps), i});
            }
        }
        if (indices.size() == 2 && tokens.get(indices.get(0)[2]).text.length() == 1) {
            MToken second = tokens.get(indices.get(1)[2]);
            second.phonemes = MisakiLexicon.applyStress(second.phonemes, -0.5);
            return;
        }
        int primaries = indices.stream().mapToInt(x -> x[0]).sum();
        if (indices.size() < 2 || primaries <= (indices.size() + 1) / 2) {
            return;
        }
        indices.sort((a, b) -> {
            for (int k = 0; k < 3; k++) {
                int c = Integer.compare(a[k], b[k]);
                if (c != 0) {
                    return c;
                }
            }
            return 0;
        });
        for (int[] index : indices.subList(0, indices.size() / 2)) {
            MToken tk = tokens.get(index[2]);
            tk.phonemes = MisakiLexicon.applyStress(tk.phonemes, -0.5);
        }
    }

    private static boolean allIn(String text, String chars) {
        for (int i = 0; i < text.length(); i++) {
            if (chars.indexOf(text.charAt(i)) < 0) {
                return false;
            }
        }
        return true;
    }

    private static boolean allAsciiLetters(String text) {
        for (int i = 0; i < text.length(); i++) {
            char c = Character.toLowerCase(text.charAt(i));
            if (c < 'a' || c > 'z') {
                return false;
            }
        }
        return true;
    }
}
