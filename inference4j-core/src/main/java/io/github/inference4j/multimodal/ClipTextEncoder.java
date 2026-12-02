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

package io.github.inference4j.multimodal;

import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.processing.MathOps;
import io.github.inference4j.processing.TruncationGuard;
import io.github.inference4j.processing.TruncationPolicy;
import io.github.inference4j.tokenizer.BpeTokenizer;
import io.github.inference4j.tokenizer.EncodedInput;
import io.github.inference4j.tokenizer.Tokenizer;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * CLIP text encoder — maps text to 512-dimensional L2-normalized embeddings
 * in a shared image-text vector space.
 *
 * <p>CLIP (Contrastive Language-Image Pre-training) by
 * <a href="https://arxiv.org/abs/2103.00020">Radford et al. (2021)</a> trains
 * paired image and text encoders so that matching image-text pairs have high
 * cosine similarity. This wrapper runs the <strong>text encoder</strong> half.
 * Pair it with {@link ClipImageEncoder} for cross-modal retrieval or zero-shot
 * classification.
 *
 * <h2>Tokenization</h2>
 * <p>Uses byte-level BPE tokenization ({@link BpeTokenizer}) with CLIP's vocabulary.
 * The tokenizer is automatically loaded from {@code vocab.json} and {@code merges.txt}
 * in the model directory. BOS ({@code <|startoftext|>}) and EOS
 * ({@code <|endoftext|>}) tokens are added automatically, and sequences are padded
 * to 77 tokens. {@link #encodeBatch(List)} runs several texts through the model at once when the text model
 * has dynamic batch and sequence dimensions, padding them to the longest text instead.
 *
 * <h2>Quick start</h2>
 * <pre>{@code
 * try (ClipTextEncoder encoder = ClipTextEncoder.builder().build()) {
 *     float[] embedding = encoder.encode("a photo of a cat");
 *     // 512-dim L2-normalized vector
 * }
 * }</pre>
 *
 * <h2>Zero-shot classification</h2>
 * <pre>{@code
 * try (ClipImageEncoder imageEncoder = ClipImageEncoder.builder().build();
 *      ClipTextEncoder textEncoder = ClipTextEncoder.builder().build()) {
 *
 *     float[] imageEmb = imageEncoder.encode(ImageIO.read(Path.of("photo.jpg").toFile()));
 *     float[] catEmb = textEncoder.encode("a photo of a cat");
 *     float[] dogEmb = textEncoder.encode("a photo of a dog");
 *
 *     // Higher dot product = better match
 *     float catScore = dot(imageEmb, catEmb);
 *     float dogScore = dot(imageEmb, dogEmb);
 * }
 * }</pre>
 *
 * @see ClipImageEncoder
 * @see TextEmbedder
 */
public class ClipTextEncoder implements TextEmbedder {

    private static final String DEFAULT_MODEL_ID = "inference4j/clip-vit-base-patch32";
    private static final String TEXT_MODEL_FILE = "text_model.onnx";

    private static final Pattern CLIP_PATTERN = Pattern.compile(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+",
            Pattern.CASE_INSENSITIVE
    );

    /** The most texts one batched run encodes; longer lists run in chunks of this size. */
    private static final int MAX_BATCH = 32;

    private final InferenceSession session;
    private final Tokenizer tokenizer;
    private final TruncationGuard truncationGuard;
    private final boolean batched;

    private ClipTextEncoder(InferenceSession session, Tokenizer tokenizer, TruncationGuard truncationGuard) {
        this.session = session;
        this.tokenizer = tokenizer;
        this.truncationGuard = truncationGuard;
        this.batched = hasDynamicBatchAndSequence(session);
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public float[] encode(String text) {
        return encodeBatch(List.of(text)).get(0);
    }

    /**
     * Encodes several texts, returning one L2-normalized embedding per text, in order.
     *
     * <p>When the text model declares dynamic batch and sequence dimensions, the texts run through the model
     * together, padded to the longest of them. A text model with a fixed sequence length (such as the original
     * {@code [batch, 77]} export) encodes them one at a time. Both give the same embeddings: CLIP's text
     * transformer is causal and pools at the end-of-text token, so padding after it does not change the result.
     */
    @Override
    public List<float[]> encodeBatch(List<String> texts) {
        List<EncodedInput> encoded = new ArrayList<>(texts.size());
        for (String text : texts) {
            EncodedInput input = tokenizer.encode(text);
            truncationGuard.check(input, input.inputIds().length);
            encoded.add(input);
        }
        List<float[]> results = new ArrayList<>(texts.size());
        if (batched) {
            for (int from = 0; from < encoded.size(); from += MAX_BATCH) {
                results.addAll(runPadded(encoded.subList(from, Math.min(from + MAX_BATCH, encoded.size()))));
            }
        } else {
            for (EncodedInput input : encoded) {
                results.addAll(run(1, input.inputIds(), input.attentionMask()));
            }
        }
        return results;
    }

    /** Runs the inputs as one batch, each trimmed to its unmasked tokens and padded to the longest. */
    private List<float[]> runPadded(List<EncodedInput> inputs) {
        int[] lengths = new int[inputs.size()];
        int longest = 1;
        for (int i = 0; i < inputs.size(); i++) {
            lengths[i] = unmaskedLength(inputs.get(i).attentionMask());
            longest = Math.max(longest, lengths[i]);
        }
        long[] ids = new long[inputs.size() * longest];
        long[] mask = new long[inputs.size() * longest];
        for (int i = 0; i < inputs.size(); i++) {
            System.arraycopy(inputs.get(i).inputIds(), 0, ids, i * longest, lengths[i]);
            System.arraycopy(inputs.get(i).attentionMask(), 0, mask, i * longest, lengths[i]);
        }
        return run(inputs.size(), ids, mask);
    }

    private List<float[]> run(int batch, long[] ids, long[] mask) {
        long[] shape = {batch, ids.length / batch};
        Map<String, Tensor> inputs = new LinkedHashMap<>();
        inputs.put("input_ids", Tensor.fromLongs(ids, shape));
        inputs.put("attention_mask", Tensor.fromLongs(mask, shape));

        Map<String, Tensor> outputs = session.run(inputs);
        float[] flat = outputs.values().iterator().next().toFloats();
        int dim = flat.length / batch;
        List<float[]> embeddings = new ArrayList<>(batch);
        for (int i = 0; i < batch; i++) {
            embeddings.add(MathOps.l2Normalize(Arrays.copyOfRange(flat, i * dim, (i + 1) * dim)));
        }
        return embeddings;
    }

    /** The length up to and including the last unmasked token: padding is on the right. */
    private static int unmaskedLength(long[] attentionMask) {
        for (int i = attentionMask.length - 1; i >= 0; i--) {
            if (attentionMask[i] != 0) {
                return i + 1;
            }
        }
        return 0;
    }

    /**
     * Whether {@code input_ids} has a dynamic batch and a dynamic sequence dimension. The original CLIP text
     * export declares {@code [batch, 77]} but fails at run time for a batch above one, so a symbolic batch
     * alone is not enough: only an export with both dimensions dynamic runs texts together.
     */
    private static boolean hasDynamicBatchAndSequence(InferenceSession session) {
        long[] shape = session.inputShape("input_ids");
        return shape.length == 2 && shape[0] < 0 && shape[1] < 0;
    }

    @Override
    public void close() {
        session.close();
    }

    public static class Builder extends AbstractModelBuilder<ClipTextEncoder, Builder> {
        private Tokenizer tokenizer;
        private TruncationPolicy truncation;

        public Builder() {
            super(DEFAULT_MODEL_ID);
        }

        public Builder tokenizer(Tokenizer tokenizer) {
            this.tokenizer = tokenizer;
            return this;
        }

        /**
         * What to do with input longer than CLIP's 77-token context. Defaults to
         * {@link TruncationPolicy#TRUNCATE}, which keeps the first tokens and logs a warning.
         */
        public Builder truncation(TruncationPolicy truncation) {
            this.truncation = truncation;
            return this;
        }

        @Override
        public ClipTextEncoder build() {
            List<String> required = tokenizer != null
                    ? List.of(TEXT_MODEL_FILE) : List.of(TEXT_MODEL_FILE, "vocab.json", "merges.txt");
            return load(required, files -> create(files, tokenizer, truncation));
        }
    }

    /**
     * Creates the encoder from {@code text_model.onnx} of a CLIP model and its BPE vocabulary.
     *
     * @param files      the model's files
     * @param tokenizer  the tokenizer, or {@code null} for the model's {@code vocab.json} and {@code merges.txt}
     * @param truncation the truncation policy, or {@code null} for the default
     */
    static ClipTextEncoder create(ModelFiles files, Tokenizer tokenizer, TruncationPolicy truncation) {
        InferenceSession session = files.session(TEXT_MODEL_FILE);
        Tokenizer resolved = tokenizer != null ? tokenizer
                : BpeTokenizer.builder(files.file("vocab.json"), files.file("merges.txt"))
                        .lowercase(true)
                        .endOfWordMarker("</w>")
                        .pattern(CLIP_PATTERN)
                        .bosToken("<|startoftext|>")
                        .eosToken("<|endoftext|>")
                        .pad(true)
                        .defaultMaxLength(77)
                        .build();
        return new ClipTextEncoder(session, resolved, new TruncationGuard("ClipTextEncoder", truncation));
    }
}
