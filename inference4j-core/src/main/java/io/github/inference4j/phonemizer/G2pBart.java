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

import io.github.inference4j.generation.EncoderDecoderSession;
import io.github.inference4j.generation.ForwardResult;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Character-level BART that spells a word in misaki's phoneme alphabet (the {@code g2p-en-us} model), decoded
 * greedily as Hugging Face {@code generate(num_beams=1, max_length=64)} does.
 *
 * <p>Thread-safe: the session holds one KV cache, so decoding runs under a lock; results are memoized per word.
 */
final class G2pBart implements AutoCloseable {

    private static final int BOS = 1;
    private static final int EOS = 2;
    private static final int UNK = 3;
    private static final int FIRST_SYMBOL = 4;

    private final EncoderDecoderSession session;
    private final Map<Character, Integer> graphemeIds = new HashMap<>();
    private final Map<Integer, Character> phonemes = new HashMap<>();
    private final int maxLength;
    private final String letters;
    private final ReentrantLock lock = new ReentrantLock();
    private final Map<String, String> memo = new ConcurrentHashMap<>();

    /**
     * @param session        the encoder-decoder session, started with {@code decoder_start_token_id}
     * @param graphemeChars  {@code grapheme_chars} from {@code config.json}: a character's index is its id
     * @param phonemeChars   {@code phoneme_chars} from {@code config.json}
     * @param maxLength      {@code max_position_embeddings}: decoder positions, the start token included
     */
    G2pBart(EncoderDecoderSession session, String graphemeChars, String phonemeChars, int maxLength) {
        this.session = session;
        this.maxLength = maxLength;
        StringBuilder known = new StringBuilder();
        for (int i = FIRST_SYMBOL; i < graphemeChars.length(); i++) {
            graphemeIds.put(graphemeChars.charAt(i), i);
            known.append(graphemeChars.charAt(i));
        }
        for (int i = FIRST_SYMBOL; i < phonemeChars.length(); i++) {
            phonemes.put(i, phonemeChars.charAt(i));
        }
        this.letters = known.toString();
    }

    /** The characters the model reads; the fallback splits words on them. */
    String letters() {
        return letters;
    }

    /** The phonemes of a word, longer words in slices of {@code maxLength - 2} characters. */
    String spell(String word) {
        return memo.computeIfAbsent(word, this::decodeWord);
    }

    private String decodeWord(String word) {
        int step = maxLength - 2;
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < word.length(); i += step) {
            out.append(decodeSlice(word.substring(i, Math.min(word.length(), i + step))));
        }
        // the substitution misaki applies to its own lexicon output
        return out.toString().replace('ɾ', 'T').replace('ʔ', 't');
    }

    private String decodeSlice(String slice) {
        long[] ids = new long[slice.length() + 2];
        ids[0] = BOS;
        for (int i = 0; i < slice.length(); i++) {
            ids[i + 1] = graphemeIds.getOrDefault(slice.charAt(i), UNK);
        }
        ids[ids.length - 1] = EOS;
        StringBuilder out = new StringBuilder();
        lock.lock();
        try {
            ForwardResult step = session.prefill(ids);
            // the decoder start token takes the first of maxLength positions
            for (int generated = 1; generated < maxLength; generated++) {
                int next = argmax(step.logits());
                if (next == EOS) {
                    break;
                }
                Character symbol = phonemes.get(next);
                if (symbol != null) {
                    out.append(symbol);
                }
                if (generated + 1 >= maxLength) {
                    break;
                }
                step = session.decode(next);
            }
        } finally {
            session.resetCache();
            lock.unlock();
        }
        return out.toString();
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    }

    @Override
    public void close() {
        lock.lock();
        try {
            session.close();
        } finally {
            lock.unlock();
        }
    }
}
