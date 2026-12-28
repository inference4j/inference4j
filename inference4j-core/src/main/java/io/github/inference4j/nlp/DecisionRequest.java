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
 * Immutable request carrying input text, optional global instructions, and one or more named
 * {@link DecisionQuestion questions}.
 *
 * <p>Question order is preserved via {@link LinkedHashMap}. Avoid passing {@code Map.of(...)} to
 * {@link Builder#questions(Map)} because its iteration order is randomized; prefer {@link Builder#question(String, DecisionQuestion)}.
 */
public final class DecisionRequest {

    private final String text;
    private final String instructions;
    private final Map<String, DecisionQuestion> questions;

    private DecisionRequest(String text, String instructions, Map<String, DecisionQuestion> questions) {
        if (text == null) {
            throw new IllegalArgumentException("DecisionRequest text must not be null");
        }
        if (questions == null || questions.isEmpty()) {
            throw new IllegalArgumentException("DecisionRequest requires at least one question");
        }
        Map<String, DecisionQuestion> copy = new LinkedHashMap<>();
        for (Map.Entry<String, DecisionQuestion> entry : questions.entrySet()) {
            String id = entry.getKey();
            if (id == null || id.isBlank()) {
                throw new IllegalArgumentException("DecisionRequest question ID must not be null or blank");
            }
            if (entry.getValue() == null) {
                throw new IllegalArgumentException("DecisionRequest question must not be null for ID: " + id);
            }
            copy.put(id, entry.getValue());
        }
        this.text = text;
        this.instructions = (instructions != null && !instructions.isBlank()) ? instructions : null;
        this.questions = Collections.unmodifiableMap(copy);
    }

    /** Creates a single-question request. */
    public static DecisionRequest of(String text, String questionId, DecisionQuestion question) {
        return builder(text).question(questionId, question).build();
    }

    /** Starts a fluent builder preserving question insertion order. */
    public static Builder builder(String text) {
        return new Builder(text);
    }

    public String text() {
        return text;
    }

    /** Optional global instructions prepended to each question prompt, or {@code null}. */
    public String instructions() {
        return instructions;
    }

    /** Unmodifiable insertion-ordered map of question IDs to questions. */
    public Map<String, DecisionQuestion> questions() {
        return questions;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof DecisionRequest that)) {
            return false;
        }
        return text.equals(that.text)
                && Objects.equals(instructions, that.instructions)
                && questions.equals(that.questions);
    }

    @Override
    public int hashCode() {
        return Objects.hash(text, instructions, questions);
    }

    @Override
    public String toString() {
        return "DecisionRequest{textLength=" + text.length()
                + ", instructions=" + (instructions != null)
                + ", questions=" + questions.keySet() + '}';
    }

    /** Fluent builder for {@link DecisionRequest}. */
    public static final class Builder {

        private final String text;
        private String instructions;
        private final Map<String, DecisionQuestion> questions = new LinkedHashMap<>();

        private Builder(String text) {
            this.text = text;
        }

        public Builder instructions(String instructions) {
            this.instructions = instructions;
            return this;
        }

        public Builder question(String id, DecisionQuestion question) {
            if (id == null || id.isBlank()) {
                throw new IllegalArgumentException("DecisionRequest question ID must not be null or blank");
            }
            if (question == null) {
                throw new IllegalArgumentException("DecisionRequest question must not be null for ID: " + id);
            }
            if (questions.containsKey(id)) {
                throw new IllegalArgumentException("Duplicate DecisionRequest question ID: " + id);
            }
            questions.put(id, question);
            return this;
        }

        /** Adds every question in the map's iteration order (avoid {@code Map.of(...)}). */
        public Builder questions(Map<String, DecisionQuestion> questions) {
            if (questions == null) {
                throw new IllegalArgumentException("DecisionRequest questions map must not be null");
            }
            for (Map.Entry<String, DecisionQuestion> entry : questions.entrySet()) {
                question(entry.getKey(), entry.getValue());
            }
            return this;
        }

        public DecisionRequest build() {
            return new DecisionRequest(text, instructions, questions);
        }
    }
}
