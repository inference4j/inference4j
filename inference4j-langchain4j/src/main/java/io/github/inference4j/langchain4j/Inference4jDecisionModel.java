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

package io.github.inference4j.langchain4j;

import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.decision.listener.DecisionModelListener;
import dev.langchain4j.model.decision.request.ChoiceQuestion;
import dev.langchain4j.model.decision.request.DecisionRequest;
import dev.langchain4j.model.decision.request.DecisionRequestParameters;
import dev.langchain4j.model.decision.request.DefaultDecisionRequestParameters;
import dev.langchain4j.model.decision.request.Question;
import dev.langchain4j.model.decision.request.ScaleQuestion;
import dev.langchain4j.model.decision.request.YesNoQuestion;
import dev.langchain4j.model.decision.response.ChoiceAnswer;
import dev.langchain4j.model.decision.response.DecisionAnswer;
import dev.langchain4j.model.decision.response.DecisionResponse;
import dev.langchain4j.model.decision.response.DecisionResponseMetadata;
import dev.langchain4j.model.decision.response.ScaleAnswer;
import dev.langchain4j.model.decision.response.YesNoAnswer;
import io.github.inference4j.nlp.Decisions;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/**
 * Experimental LangChain4j {@link dev.langchain4j.model.decision.DecisionModel} backed by an
 * in-process inference4j {@link io.github.inference4j.nlp.DecisionModel}.
 *
 * <p>Experimental API: follows LangChain4j's {@code @Experimental} decision model contract,
 * which may change across LangChain4j minor releases.
 *
 * <p>The adapter owns the wrapped model: {@link #close()} closes it. Thread-safe when the
 * underlying {@code DecisionModel} is thread-safe (e.g., {@code GliclassDecisionModel}).
 */
public class Inference4jDecisionModel
        implements dev.langchain4j.model.decision.DecisionModel, AutoCloseable {

    private final io.github.inference4j.nlp.DecisionModel decisionModel;
    private final String modelName;
    private final Executor executor;
    private final List<DecisionModelListener> listeners;

    /**
     * Creates an adapter using default settings (sync-only, no {@code modelName}, no listeners).
     *
     * @param decisionModel the inference4j decision model to delegate to; closed by {@link #close()}
     */
    public Inference4jDecisionModel(io.github.inference4j.nlp.DecisionModel decisionModel) {
        this(builder().decisionModel(decisionModel));
    }

    private Inference4jDecisionModel(Builder builder) {
        this.decisionModel = Objects.requireNonNull(builder.decisionModel, "decisionModel is required");
        this.modelName = (builder.modelName != null && !builder.modelName.isBlank()) ? builder.modelName : null;
        this.executor = builder.executor;
        this.listeners = List.copyOf(builder.listeners);
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public DecisionResponse doDecide(DecisionRequest request) {
        Objects.requireNonNull(request, "request is required");
        validateModelName(request.parameters());

        String text = DecisionInputs.toText(request.input());
        String instructions = request.instructions();

        io.github.inference4j.nlp.DecisionRequest.Builder coreBuilder =
                io.github.inference4j.nlp.DecisionRequest.builder(text);
        if (instructions != null && !instructions.isBlank()) {
            coreBuilder.instructions(instructions);
        }
        for (Map.Entry<String, Question> entry : request.questions().entrySet()) {
            coreBuilder.question(entry.getKey(), toCoreQuestion(entry.getValue()));
        }

        Decisions decisions = decisionModel.decide(coreBuilder.build());

        Map<String, DecisionAnswer> answers = new LinkedHashMap<>();
        for (Map.Entry<String, Question> entry : request.questions().entrySet()) {
            String name = entry.getKey();
            Question question = entry.getValue();
            answers.put(name, toLangChain4jAnswer(question, decisions.get(name)));
        }

        DecisionResponse.Builder responseBuilder = DecisionResponse.builder().answers(answers);
        if (modelName != null) {
            responseBuilder.metadata(DecisionResponseMetadata.builder().modelName(modelName).build());
        }
        return responseBuilder.build();
    }

    @Override
    public CompletableFuture<DecisionResponse> doDecideAsync(DecisionRequest request) {
        if (executor == null) {
            // Delegates to LangChain4j's default AsyncNotSupported failed future
            // without importing dev.langchain4j.internal.AsyncNotSupported.
            return dev.langchain4j.model.decision.DecisionModel.super.doDecideAsync(request);
        }
        return CompletableFuture.supplyAsync(() -> doDecide(request), executor);
    }

    @Override
    public DecisionRequestParameters defaultRequestParameters() {
        if (modelName == null) {
            return DecisionRequestParameters.EMPTY;
        }
        return DefaultDecisionRequestParameters.builder().modelName(modelName).build();
    }

    @Override
    public List<DecisionModelListener> listeners() {
        return listeners;
    }

    @Override
    public void close() {
        decisionModel.close();
    }

    private void validateModelName(DecisionRequestParameters parameters) {
        if (parameters == null) {
            return;
        }
        String requested = parameters.modelName();
        if (requested != null && !Objects.equals(requested, modelName)) {
            throw new UnsupportedFeatureException(
                    "Inference4jDecisionModel cannot switch models per request: requested '"
                            + requested + "', configured '" + modelName + "'");
        }
    }

    private static io.github.inference4j.nlp.DecisionQuestion toCoreQuestion(Question question) {
        if (question instanceof ChoiceQuestion choice) {
            io.github.inference4j.nlp.ChoiceQuestion.Builder builder =
                    io.github.inference4j.nlp.ChoiceQuestion.builder(choice.text());
            for (Map.Entry<String, String> opt : choice.options().entrySet()) {
                builder.option(opt.getKey(), opt.getValue());
            }
            return builder.build();
        }
        if (question instanceof YesNoQuestion yesNo) {
            return io.github.inference4j.nlp.YesNoQuestion.of(yesNo.text(), yesNo.yesWhen(), yesNo.noWhen());
        }
        if (question instanceof ScaleQuestion scale) {
            List<String> levels = scale.levels();
            List<String> descriptions = scale.levelDescriptions();
            io.github.inference4j.nlp.ScaleQuestion.Builder builder =
                    io.github.inference4j.nlp.ScaleQuestion.builder(scale.text());
            for (int i = 0; i < levels.size(); i++) {
                String description = (descriptions != null && i < descriptions.size()) ? descriptions.get(i) : null;
                builder.level(levels.get(i), description);
            }
            return builder.build();
        }
        throw new UnsupportedFeatureException(
                "Inference4jDecisionModel does not support Question type: "
                        + (question == null ? "null" : question.getClass().getSimpleName()));
    }

    private static DecisionAnswer toLangChain4jAnswer(
            Question question,
            io.github.inference4j.nlp.DecisionAnswer answer) {
        if (answer instanceof io.github.inference4j.nlp.ChoiceAnswer choice) {
            Map<String, Double> probabilities = new LinkedHashMap<>();
            for (Map.Entry<String, Float> entry : choice.probabilities().entrySet()) {
                probabilities.put(entry.getKey(), clamp(entry.getValue(), 0.0, 1.0));
            }
            return ChoiceAnswer.builder()
                    .value(choice.choice())
                    .probabilities(probabilities)
                    .confidence(clamp(choice.confidence(), 0.0, 1.0))
                    .build();
        }
        if (answer instanceof io.github.inference4j.nlp.YesNoAnswer yesNo) {
            return YesNoAnswer.from(clamp(yesNo.probability(), 0.0, 1.0));
        }
        if (answer instanceof io.github.inference4j.nlp.ScaleAnswer scale) {
            int maxLevel = ((ScaleQuestion) question).levels().size() - 1;
            List<Double> probabilities = new ArrayList<>(scale.probabilities().size());
            for (Float p : scale.probabilities()) {
                probabilities.add(clamp(p, 0.0, 1.0));
            }
            return ScaleAnswer.builder()
                    .mean(clamp(scale.expectedScore(), 0.0, maxLevel))
                    .probabilities(probabilities)
                    .confidence(clamp(scale.confidence(), 0.0, 1.0))
                    .build();
        }
        throw new IllegalStateException(
                "Unexpected answer type from DecisionModel: " + answer.getClass().getName());
    }

    /**
     * Converts float to double and clamps minor floating-point rounding drift to {@code [min, max]}.
     * Leaves {@code NaN} and infinities unchanged so LangChain4j validation fails loudly.
     */
    private static double clamp(float value, double min, double max) {
        double d = value;
        if (!Double.isFinite(d)) {
            return d;
        }
        if (d < min) {
            return min;
        }
        if (d > max) {
            return max;
        }
        return d;
    }

    /**
     * Builder for {@link Inference4jDecisionModel}.
     */
    public static final class Builder {

        private io.github.inference4j.nlp.DecisionModel decisionModel;
        private String modelName;
        private Executor executor;
        private List<DecisionModelListener> listeners = List.of();

        private Builder() {
        }

        /** Sets the wrapped inference4j decision model (required). */
        public Builder decisionModel(io.github.inference4j.nlp.DecisionModel decisionModel) {
            this.decisionModel = decisionModel;
            return this;
        }

        /**
         * Optional model name reported by {@link #modelName()}, {@link #defaultRequestParameters()}, and
         * {@link DecisionResponseMetadata#modelName()}.
         */
        public Builder modelName(String modelName) {
            this.modelName = modelName;
            return this;
        }

        /**
         * Optional executor used by {@link #doDecideAsync(DecisionRequest)}. When unset, async calls fail with
         * LangChain4j's {@code AsyncNotSupported} exception.
         */
        public Builder executor(Executor executor) {
            this.executor = executor;
            return this;
        }

        /** Sets listeners notified on every request, response, and error. */
        public Builder listeners(List<DecisionModelListener> listeners) {
            this.listeners = listeners == null ? List.of() : List.copyOf(listeners);
            return this;
        }

        public Inference4jDecisionModel build() {
            return new Inference4jDecisionModel(this);
        }
    }
}
