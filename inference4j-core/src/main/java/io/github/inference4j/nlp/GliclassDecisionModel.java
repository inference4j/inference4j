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

package io.github.inference4j.nlp;

import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.InputTooLongException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.processing.TruncationGuard;
import io.github.inference4j.processing.TruncationPolicy;
import io.github.inference4j.tokenizer.SpecialTokens;
import io.github.inference4j.tokenizer.Tokenizer;
import io.github.inference4j.tokenizer.TokenizerJsonParser;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * {@link DecisionModel} backed by Knowledgator's
 * <a href="https://huggingface.co/inference4j/gliclass-v4-edge">GLiClass v4 Edge</a> model
 * (DeBERTa-v3-large uni-encoder with built-in calibrator, dynamic int8 ONNX, ~617 MiB, Apache-2.0).
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * try (var model = GliclassDecisionModel.builder().build()) {
 *     Decisions result = model.decide(DecisionRequest.builder(ticket)
 *             .question("team", ChoiceQuestion.builder("Which team should handle this ticket?")
 *                     .option("billing", "Invoices, VAT, refunds, charges")
 *                     .option("support", "Bugs, API errors, outages")
 *                     .build())
 *             .question("urgent", YesNoQuestion.of("Does this need action within the hour?"))
 *             .question("severity", ScaleQuestion.of("How severe is this?", "low", "medium", "high", "critical"))
 *             .build());
 * }
 * }</pre>
 *
 * <h2>Sequence layout and safety</h2>
 * <p>Each question is evaluated in its own unpadded forward pass ({@code batch = 1}) formatted as:
 * {@code [CLS] <<LABEL>> label_1 <<LABEL>> label_2 ... <<SEP>> prompt text [SEP]}.
 * Scoring one question per call avoids activation-quantization cross-talk between questions in a padded batch.
 * User-supplied text and label descriptions are tokenized with {@code added_tokens} disabled so literal
 * marker strings (such as {@code <<LABEL>>}, {@code <<SEP>>}, or {@code [SEP]}) cannot forge extra labels or
 * inject special token IDs.
 *
 * <h2>Truncation</h2>
 * <p>Up to {@link Builder#maxLength(int) maxLength} tokens (default {@code 2048}) are accepted. When the
 * sequence exceeds {@code maxLength}, only the tail of {@link DecisionRequest#text()} is truncated under
 * {@link TruncationPolicy#TRUNCATE}. If the labels and prompt alone leave fewer than one token for the input
 * text, {@link InputTooLongException} is always thrown regardless of truncation policy.
 *
 * <p>Instances are thread-safe and meant to be shared. Calibrated probabilities can drift on domains far from
 * training; treat safety, moderation, legal, or medical decisions as signals for review.
 *
 * @see DecisionModel
 */
public class GliclassDecisionModel implements DecisionModel {

    /** Default Hugging Face repository (dynamic int8, ~617 MiB, Apache-2.0). */
    public static final String DEFAULT_MODEL_ID = "inference4j/gliclass-v4-edge";
    /** Default maximum sequence length matching the upstream model. */
    public static final int DEFAULT_MAX_LENGTH = 2048;
    /** Default threshold for {@link YesNoAnswer#value()}. */
    public static final float DEFAULT_YES_NO_THRESHOLD = 0.5f;

    private static final String LABEL_MARKER = "<<LABEL>>";
    private static final String SEP_MARKER = "<<SEP>>";
    private static final long[] EMPTY_LONG = new long[0];

    private final InferenceSession session;
    private final Tokenizer userTokenizer;
    private final SpecialTokens special;
    private final long labelTokenId;
    private final long textSepTokenId;
    private final int maxLength;
    private final float yesNoThreshold;
    private final TruncationGuard truncationGuard;
    private volatile boolean closed;

    private GliclassDecisionModel(
            Builder builder,
            InferenceSession session,
            Tokenizer userTokenizer,
            SpecialTokens special,
            long labelTokenId,
            long textSepTokenId) {
        this.session = session;
        this.userTokenizer = userTokenizer;
        this.special = special;
        this.labelTokenId = labelTokenId;
        this.textSepTokenId = textSepTokenId;
        this.maxLength = builder.maxLength;
        this.yesNoThreshold = builder.yesNoThreshold;
        this.truncationGuard = new TruncationGuard("GliclassDecisionModel", builder.truncation);
    }

    /** Returns a builder for {@link #DEFAULT_MODEL_ID} ({@code inference4j/gliclass-v4-edge}). */
    public static Builder edge() {
        return new Builder();
    }

    /** Alias for {@link #edge()}. */
    public static Builder builder() {
        return edge();
    }

    @Override
    public Decisions decide(DecisionRequest request) {
        if (closed) {
            throw new IllegalStateException("GliclassDecisionModel is closed");
        }
        Objects.requireNonNull(request, "DecisionRequest must not be null");

        Map<String, DecisionAnswer> answers = new LinkedHashMap<>();
        for (Map.Entry<String, DecisionQuestion> entry : request.questions().entrySet()) {
            String questionId = entry.getKey();
            DecisionQuestion question = entry.getValue();
            String prompt = buildPrompt(request.instructions(), question.text());
            answers.put(questionId, evaluateQuestion(request.text(), prompt, question));
        }
        return new Decisions(answers);
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        session.close();
    }

    private DecisionAnswer evaluateQuestion(String text, String prompt, DecisionQuestion question) {
        if (question instanceof ChoiceQuestion choice) {
            List<String> keys = new ArrayList<>(choice.options().size());
            List<String> labels = new ArrayList<>(choice.options().size());
            for (Map.Entry<String, String> opt : choice.options().entrySet()) {
                keys.add(opt.getKey());
                String desc = opt.getValue();
                labels.add((desc != null && !desc.isBlank()) ? desc : opt.getKey());
            }
            float[] probs = scoreLabels(labels, prompt, text);
            Map<String, Float> byKey = new LinkedHashMap<>();
            int bestIdx = 0;
            for (int i = 0; i < keys.size(); i++) {
                byKey.put(keys.get(i), probs[i]);
                if (probs[i] > probs[bestIdx]) {
                    bestIdx = i;
                }
            }
            return new ChoiceAnswer(keys.get(bestIdx), probs[bestIdx], byKey);
        }
        if (question instanceof YesNoQuestion yesNo) {
            String yesLabel = yesNo.yesWhen() != null ? yesNo.yesWhen() : "yes";
            String noLabel = yesNo.noWhen() != null ? yesNo.noWhen() : "no";
            float[] probs = scoreLabels(List.of(yesLabel, noLabel), prompt, text);
            float pYes = probs[0];
            boolean value = pYes >= yesNoThreshold;
            float confidence = value ? pYes : 1.0f - pYes;
            return new YesNoAnswer(value, pYes, confidence);
        }
        if (question instanceof ScaleQuestion scale) {
            List<ScaleQuestion.Level> levels = scale.levels();
            List<String> labels = new ArrayList<>(levels.size());
            for (ScaleQuestion.Level level : levels) {
                String desc = level.description();
                labels.add((desc != null && !desc.isBlank()) ? desc : level.label());
            }
            float[] probs = scoreLabels(labels, prompt, text);
            List<Float> probList = new ArrayList<>(probs.length);
            int bestIdx = 0;
            double expected = 0.0;
            for (int i = 0; i < probs.length; i++) {
                probList.add(probs[i]);
                expected += i * (double) probs[i];
                if (probs[i] > probs[bestIdx]) {
                    bestIdx = i;
                }
            }
            return new ScaleAnswer(bestIdx, levels.get(bestIdx).label(), (float) expected, probs[bestIdx], probList);
        }
        throw new IllegalArgumentException("Unsupported DecisionQuestion type: " + question.getClass().getName());
    }

    private float[] scoreLabels(List<String> labels, String prompt, String text) {
        long[] inputIds = encodeSequence(labels, prompt, text);
        long[] attentionMask = new long[inputIds.length];
        Arrays.fill(attentionMask, 1L);
        long[] shape = {1, inputIds.length};

        Map<String, Tensor> inputs = new LinkedHashMap<>();
        inputs.put("input_ids", Tensor.fromLongs(inputIds, shape));
        inputs.put("attention_mask", Tensor.fromLongs(attentionMask, shape));

        Tensor output = session.run(inputs).values().iterator().next();
        float[] logits = output.toFloats();
        if (logits.length != labels.size()) {
            throw new InferenceException(
                    "GliclassDecisionModel returned " + logits.length + " logits for " + labels.size() + " labels");
        }
        return softmax(logits, labels.size());
    }

    long[] encodeSequence(List<String> labels, String prompt, String text) {
        long[] prefixIds = special.singlePrefix();
        long[] suffixIds = special.singleSuffix();

        int headerLen = prefixIds.length + 1; // + <<SEP>>
        List<long[]> labelIdChunks = new ArrayList<>(labels.size());
        for (String label : labels) {
            long[] labelIds = encodeUserText(label);
            labelIdChunks.add(labelIds);
            headerLen += 1 + labelIds.length; // + <<LABEL>>
        }

        int fixedOverhead = headerLen + suffixIds.length;
        String body = prompt + text;
        long[] bodyIds = encodeUserText(body);
        int totalLen = fixedOverhead + bodyIds.length;

        if (fixedOverhead >= maxLength) {
            throw new InputTooLongException("GliclassDecisionModel", totalLen, maxLength);
        }

        if (totalLen > maxLength) {
            if (text.isEmpty() || fixedOverhead + encodeUserText(prompt).length >= maxLength) {
                throw new InputTooLongException("GliclassDecisionModel", totalLen, maxLength);
            }
            truncationGuard.check(totalLen, maxLength, "tokens");
            bodyIds = Arrays.copyOf(bodyIds, maxLength - fixedOverhead);
        }

        long[] out = new long[fixedOverhead + bodyIds.length];
        int at = 0;
        System.arraycopy(prefixIds, 0, out, at, prefixIds.length);
        at += prefixIds.length;
        for (long[] chunk : labelIdChunks) {
            out[at++] = labelTokenId;
            System.arraycopy(chunk, 0, out, at, chunk.length);
            at += chunk.length;
        }
        out[at++] = textSepTokenId;
        System.arraycopy(bodyIds, 0, out, at, bodyIds.length);
        at += bodyIds.length;
        System.arraycopy(suffixIds, 0, out, at, suffixIds.length);
        return out;
    }

    private long[] encodeUserText(String text) {
        if (text == null || text.isEmpty()) {
            return EMPTY_LONG;
        }
        return userTokenizer.encode(text, Integer.MAX_VALUE).inputIds();
    }

    private static String buildPrompt(String instructions, String questionText) {
        if (instructions == null || instructions.isBlank()) {
            return questionText;
        }
        return instructions + "\n" + questionText;
    }

    private static float[] softmax(float[] logits, int count) {
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < count; i++) {
            if (logits[i] > max) {
                max = logits[i];
            }
        }
        double[] exps = new double[count];
        double sum = 0.0;
        for (int i = 0; i < count; i++) {
            double e = Math.exp(logits[i] - max);
            exps[i] = e;
            sum += e;
        }
        float[] probs = new float[count];
        for (int i = 0; i < count; i++) {
            probs[i] = (float) (exps[i] / sum);
        }
        return probs;
    }

    private static long requireAddedToken(Map<String, Integer> addedTokens, String marker, Path tokenizerJson) {
        Integer id = addedTokens.get(marker);
        if (id == null) {
            throw new ModelSourceException(
                    "GLiClass tokenizer.json missing required added token '" + marker + "': " + tokenizerJson);
        }
        return id;
    }

    /** Builder for {@link GliclassDecisionModel}. */
    public static class Builder extends AbstractModelBuilder<GliclassDecisionModel, Builder> {

        private int maxLength = DEFAULT_MAX_LENGTH;
        private TruncationPolicy truncation = TruncationPolicy.TRUNCATE;
        private float yesNoThreshold = DEFAULT_YES_NO_THRESHOLD;

        public Builder() {
            super(DEFAULT_MODEL_ID);
        }

        /**
         * Maximum sequence length including labels, prompt, text, and special tokens.
         * Defaults to {@code 2048}. Must be at least {@code 8}.
         */
        public Builder maxLength(int maxLength) {
            if (maxLength < 8) {
                throw new IllegalArgumentException("maxLength must be at least 8, got " + maxLength);
            }
            this.maxLength = maxLength;
            return this;
        }

        /**
         * Policy for sequences longer than {@link #maxLength(int)}. Defaults to {@link TruncationPolicy#TRUNCATE}.
         * Prompt/label overflow leaving fewer than one token for the input text always throws
         * {@link InputTooLongException}.
         */
        public Builder truncation(TruncationPolicy truncation) {
            this.truncation = Objects.requireNonNull(truncation, "truncation must not be null");
            return this;
        }

        /**
         * Probability threshold for {@link YesNoAnswer#value()}. Defaults to {@code 0.5}. Must be in {@code [0, 1]}.
         */
        public Builder yesNoThreshold(float yesNoThreshold) {
            if (Float.isNaN(yesNoThreshold) || yesNoThreshold < 0.0f || yesNoThreshold > 1.0f) {
                throw new IllegalArgumentException("yesNoThreshold must be in [0, 1], got " + yesNoThreshold);
            }
            this.yesNoThreshold = yesNoThreshold;
            return this;
        }

        @Override
        public GliclassDecisionModel build() {
            return load(List.of("model.onnx", "tokenizer.json"), files -> {
                Path tokPath = files.file("tokenizer.json");
                Tokenizer userTokenizer = TokenizerJsonParser.parseUnigram(tokPath, false).build();
                SpecialTokens special = TokenizerJsonParser.parseSpecialTokens(tokPath);
                Map<String, Integer> added = TokenizerJsonParser.parseAddedTokens(tokPath);
                long labelTokenId = requireAddedToken(added, LABEL_MARKER, tokPath);
                long textSepTokenId = requireAddedToken(added, SEP_MARKER, tokPath);
                return new GliclassDecisionModel(
                        this, files.session("model.onnx"), userTokenizer, special, labelTokenId, textSepTokenId);
            });
        }
    }
}
