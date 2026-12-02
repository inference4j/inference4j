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

import io.github.inference4j.ZeroShotClassifier;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.processing.MathOps;
import io.github.inference4j.tokenizer.Tokenizer;
import io.github.inference4j.vision.Classification;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Zero-shot image classifier powered by CLIP — classify images using arbitrary
 * text labels with no training required.
 *
 * <p>Wraps {@link ClipImageEncoder} and {@link ClipTextEncoder} to provide a
 * familiar {@link ZeroShotClassifier} API. Labels are provided per call,
 * allowing the same classifier instance to be reused for different label sets
 * without rebuilding ONNX sessions.
 *
 * <h2>Quick start</h2>
 * <pre>{@code
 * try (ClipClassifier classifier = ClipClassifier.builder().build()) {
 *     List<Classification> results = classifier.classify(
 *             Path.of("photo.jpg"), List.of("cat", "dog", "bird"));
 *     System.out.println(results.get(0).label()); // "cat"
 * }
 * }</pre>
 *
 * <h2>Prompt tips</h2>
 * <p>CLIP was trained on natural language captions, so passing full prompt text
 * as labels produces better results. For example, instead of {@code "cat"},
 * pass {@code "a photo of a cat"}.
 *
 * <h2>Confidences</h2>
 * <p>Like CLIP itself, the classifier multiplies the cosine similarities by the model's learned logit scale
 * before the softmax ({@code logit_scale.exp() * image_embeds @ text_embeds.T} in the reference
 * implementation). The default, {@value Builder#DEFAULT_LOGIT_SCALE}, is the trained value of the OpenAI CLIP
 * checkpoints; set {@link Builder#logitScale(float)} for a checkpoint trained to a different value.
 *
 * <h2>Label embeddings</h2>
 * <p>Label sets usually repeat from call to call, so the classifier keeps the text embeddings of the most
 * recently used labels, keyed by the exact label text, and encodes only the labels it has not seen. The cache
 * belongs to the classifier instance, is safe to share across threads, and holds up to
 * {@value Builder#DEFAULT_LABEL_CACHE_SIZE} labels by default; see {@link Builder#labelCacheSize(int)}. Labels
 * that miss the cache are encoded together in one text-model run when the model supports it (see
 * {@link ClipTextEncoder#encodeBatch(List)}).
 *
 * @see ClipImageEncoder
 * @see ClipTextEncoder
 * @see ZeroShotClassifier
 */
public class ClipClassifier implements ZeroShotClassifier<BufferedImage, Classification> {

    private final ClipImageEncoder imageEncoder;
    private final ClipTextEncoder textEncoder;
    private final float logitScale;
    private final LabelCache labelCache;

    private ClipClassifier(ClipImageEncoder imageEncoder, ClipTextEncoder textEncoder, float logitScale,
                           int labelCacheSize) {
        this.imageEncoder = imageEncoder;
        this.textEncoder = textEncoder;
        this.logitScale = logitScale;
        this.labelCache = labelCacheSize > 0 ? new LabelCache(labelCacheSize) : null;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public List<Classification> classify(BufferedImage image, List<String> candidateLabels) {
        return classify(image, candidateLabels, candidateLabels.size());
    }

    public List<Classification> classify(BufferedImage image, List<String> candidateLabels, int topK) {
        if (candidateLabels.isEmpty()) {
            return List.of();
        }
        float[] imageEmbedding = imageEncoder.encode(image);
        float[][] labelEmbeddings = encodeLabels(candidateLabels);
        return toClassifications(imageEmbedding, labelEmbeddings, candidateLabels, topK, logitScale);
    }

    public List<Classification> classify(Path imagePath, List<String> candidateLabels) {
        return classify(imagePath, candidateLabels, candidateLabels.size());
    }

    public List<Classification> classify(Path imagePath, List<String> candidateLabels, int topK) {
        BufferedImage image = loadImage(imagePath);
        return classify(image, candidateLabels, topK);
    }

    @Override
    public void close() {
        ModelFiles.closeAll(imageEncoder, textEncoder);
    }

    private float[][] encodeLabels(List<String> labels) {
        if (labelCache == null) {
            return textEncoder.encodeBatch(labels).toArray(new float[0][]);
        }
        float[][] embeddings = new float[labels.size()][];
        Set<String> missing = new LinkedHashSet<>();
        for (int i = 0; i < labels.size(); i++) {
            embeddings[i] = labelCache.get(labels.get(i));
            if (embeddings[i] == null) {
                missing.add(labels.get(i));
            }
        }
        if (missing.isEmpty()) {
            return embeddings;
        }
        List<String> toEncode = new ArrayList<>(missing);
        List<float[]> encoded = textEncoder.encodeBatch(toEncode);
        Map<String, float[]> fresh = new HashMap<>();
        for (int i = 0; i < toEncode.size(); i++) {
            fresh.put(toEncode.get(i), encoded.get(i));
            labelCache.put(toEncode.get(i), encoded.get(i));
        }
        for (int i = 0; i < labels.size(); i++) {
            if (embeddings[i] == null) {
                embeddings[i] = fresh.get(labels.get(i));
            }
        }
        return embeddings;
    }

    /**
     * A bounded, least-recently-used map from label text to its text embedding. A lock guards it; encoding
     * happens outside the lock, so two threads that miss the same label at once may both encode it.
     */
    private static final class LabelCache {
        private final Map<String, float[]> entries;

        LabelCache(int maxSize) {
            this.entries = new LinkedHashMap<>(16, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, float[]> eldest) {
                    return size() > maxSize;
                }
            };
        }

        synchronized float[] get(String label) {
            return entries.get(label);
        }

        synchronized void put(String label, float[] embedding) {
            entries.put(label, embedding);
        }
    }

    static List<Classification> toClassifications(float[] imageEmbedding,
                                                   float[][] labelEmbeddings,
                                                   List<String> labels, int topK, float logitScale) {
        // Both embeddings are L2-normalized, so the dot product is the cosine similarity
        float[] logits = new float[labelEmbeddings.length];
        for (int i = 0; i < labelEmbeddings.length; i++) {
            logits[i] = logitScale * MathOps.dotProduct(imageEmbedding, labelEmbeddings[i]);
        }

        float[] probabilities = MathOps.softmax(logits);
        int[] topIndices = MathOps.topK(probabilities, topK);

        List<Classification> results = new ArrayList<>(topIndices.length);
        for (int idx : topIndices) {
            results.add(new Classification(labels.get(idx), idx, probabilities[idx]));
        }
        return results;
    }

    private static BufferedImage loadImage(Path path) {
        try {
            BufferedImage image = ImageIO.read(path.toFile());
            if (image == null) {
                throw new InferenceException("Unsupported image format: " + path);
            }
            return image;
        } catch (IOException e) {
            throw new InferenceException("Failed to read image: " + path, e);
        }
    }

    public static class Builder extends AbstractModelBuilder<ClipClassifier, Builder> {
        private static final String DEFAULT_MODEL_ID = "inference4j/clip-vit-base-patch32";
        private static final List<String> MODEL_FILES =
                List.of("vision_model.onnx", "text_model.onnx", "vocab.json", "merges.txt");

        /**
         * The trained {@code logit_scale.exp()} of the OpenAI CLIP checkpoints (training clamps it at 100).
         */
        public static final float DEFAULT_LOGIT_SCALE = 100f;

        /** How many label embeddings the classifier keeps by default (about 2 KB each for a 512-dim model). */
        public static final int DEFAULT_LABEL_CACHE_SIZE = 256;

        private float logitScale = DEFAULT_LOGIT_SCALE;
        private int labelCacheSize = DEFAULT_LABEL_CACHE_SIZE;
        private Tokenizer tokenizer;

        public Builder() {
            super(DEFAULT_MODEL_ID);
        }

        /**
         * Sets the factor applied to the cosine similarities before the softmax: the model's
         * {@code logit_scale.exp()}. Defaults to {@value #DEFAULT_LOGIT_SCALE}, the trained value of the
         * OpenAI CLIP checkpoints. Only the confidences change; the ranking does not.
         *
         * @param logitScale a positive, finite scale
         * @return this builder
         */
        public Builder logitScale(float logitScale) {
            if (!(logitScale > 0f) || Float.isInfinite(logitScale)) {
                throw new IllegalArgumentException("logitScale must be positive and finite, got: " + logitScale);
            }
            this.logitScale = logitScale;
            return self();
        }

        /**
         * Sets how many label embeddings the classifier keeps, least recently used first out. Labels are keyed
         * by their exact text and the cache belongs to the built classifier. Defaults to
         * {@value #DEFAULT_LABEL_CACHE_SIZE}; {@code 0} disables the cache, so every call encodes its labels.
         *
         * @param labelCacheSize the number of labels to keep, {@code 0} or more
         * @return this builder
         */
        public Builder labelCacheSize(int labelCacheSize) {
            if (labelCacheSize < 0) {
                throw new IllegalArgumentException("labelCacheSize must be 0 or more, got: " + labelCacheSize);
            }
            this.labelCacheSize = labelCacheSize;
            return self();
        }

        /**
         * Sets the tokenizer for the labels. Defaults to CLIP's byte-level BPE tokenizer built from the model's
         * {@code vocab.json} and {@code merges.txt}, which are then not required.
         *
         * @param tokenizer the label tokenizer
         * @return this builder
         */
        public Builder tokenizer(Tokenizer tokenizer) {
            this.tokenizer = tokenizer;
            return self();
        }

        @Override
        public ClipClassifier build() {
            List<String> required = tokenizer != null ? MODEL_FILES.subList(0, 2) : MODEL_FILES;
            // Both encoders read one opened snapshot, so an update between them cannot mix two revisions
            return load(required, files -> new ClipClassifier(ClipImageEncoder.create(files, null),
                    ClipTextEncoder.create(files, tokenizer, null), logitScale, labelCacheSize));
        }
    }
}
