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

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Immutable results returned by {@link DecisionModel#decide(DecisionRequest)}, keyed by question ID in
 * request insertion order.
 */
public final class Decisions {

    private final Map<String, DecisionAnswer> answers;

    public Decisions(Map<String, DecisionAnswer> answers) {
        if (answers == null || answers.isEmpty()) {
            throw new IllegalArgumentException("Decisions answers must not be null or empty");
        }
        this.answers = Collections.unmodifiableMap(new LinkedHashMap<>(answers));
    }

    /** Unmodifiable insertion-ordered map of all answers keyed by question ID. */
    public Map<String, DecisionAnswer> answers() {
        return answers;
    }

    /** Returns the answer for {@code questionId}, throwing {@link IllegalArgumentException} if absent. */
    public DecisionAnswer get(String questionId) {
        DecisionAnswer answer = answers.get(questionId);
        if (answer == null) {
            throw new IllegalArgumentException("Unknown question ID: " + questionId);
        }
        return answer;
    }

    /** Returns the answer for {@code questionId} as a {@link ChoiceAnswer}. */
    public ChoiceAnswer choice(String questionId) {
        DecisionAnswer answer = get(questionId);
        if (answer instanceof ChoiceAnswer choiceAnswer) {
            return choiceAnswer;
        }
        throw new IllegalArgumentException("Question '" + questionId + "' is "
                + answer.getClass().getSimpleName() + ", expected ChoiceAnswer");
    }

    /** Returns the answer for {@code questionId} as a {@link YesNoAnswer}. */
    public YesNoAnswer yesNo(String questionId) {
        DecisionAnswer answer = get(questionId);
        if (answer instanceof YesNoAnswer yesNoAnswer) {
            return yesNoAnswer;
        }
        throw new IllegalArgumentException("Question '" + questionId + "' is "
                + answer.getClass().getSimpleName() + ", expected YesNoAnswer");
    }

    /** Returns the answer for {@code questionId} as a {@link ScaleAnswer}. */
    public ScaleAnswer scale(String questionId) {
        DecisionAnswer answer = get(questionId);
        if (answer instanceof ScaleAnswer scaleAnswer) {
            return scaleAnswer;
        }
        throw new IllegalArgumentException("Question '" + questionId + "' is "
                + answer.getClass().getSimpleName() + ", expected ScaleAnswer");
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof Decisions that)) {
            return false;
        }
        return answers.equals(that.answers);
    }

    @Override
    public int hashCode() {
        return Objects.hash(answers);
    }

    @Override
    public String toString() {
        return "Decisions{answers=" + answers + '}';
    }
}
