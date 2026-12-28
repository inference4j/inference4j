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

import io.github.inference4j.InferenceTask;

/**
 * Answers one or more typed, closed-set questions ({@link ChoiceQuestion}, {@link YesNoQuestion},
 * {@link ScaleQuestion}) about an input text and returns calibrated probability distributions without
 * generating text.
 *
 * <pre>{@code
 * try (DecisionModel model = GliclassDecisionModel.builder().build()) {
 *     ChoiceAnswer team = model.decide(ticket, ChoiceQuestion.of(
 *             "Which team should handle this ticket?", "billing", "technical_support", "security"));
 * }
 * }</pre>
 *
 * @see GliclassDecisionModel
 * @see DecisionRequest
 * @see Decisions
 */
public interface DecisionModel extends InferenceTask<DecisionRequest, Decisions>, AutoCloseable {

    /**
     * Evaluates every question in {@code request} against {@link DecisionRequest#text()} and returns
     * the corresponding typed answers keyed by question ID in insertion order.
     */
    Decisions decide(DecisionRequest request);

    @Override
    default Decisions run(DecisionRequest input) {
        return decide(input);
    }

    /** Convenience overload for a single {@link ChoiceQuestion}. */
    default ChoiceAnswer decide(String text, ChoiceQuestion question) {
        return decide(DecisionRequest.of(text, "q", question)).choice("q");
    }

    /** Convenience overload for a single {@link YesNoQuestion}. */
    default YesNoAnswer decide(String text, YesNoQuestion question) {
        return decide(DecisionRequest.of(text, "q", question)).yesNo("q");
    }

    /** Convenience overload for a single {@link ScaleQuestion}. */
    default ScaleAnswer decide(String text, ScaleQuestion question) {
        return decide(DecisionRequest.of(text, "q", question)).scale("q");
    }

    @Override
    void close();
}
