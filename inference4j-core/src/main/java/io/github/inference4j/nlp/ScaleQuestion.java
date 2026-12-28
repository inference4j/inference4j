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

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * An ordinal scale question with at least two ordered {@link Level levels} (lowest first).
 *
 * @param text   non-blank question text
 * @param levels ordered list of at least two levels with unique non-blank labels
 */
public record ScaleQuestion(String text, List<Level> levels) implements DecisionQuestion {

    /**
     * A single ordered point on a {@link ScaleQuestion}.
     *
     * @param label       non-blank level label returned in {@link ScaleAnswer#label()}
     * @param description optional rubric description; when {@code null} or blank, {@code label} is used
     */
    public record Level(String label, String description) {

        public Level {
            if (label == null || label.isBlank()) {
                throw new IllegalArgumentException("ScaleQuestion.Level label must not be null or blank");
            }
            description = (description != null && !description.isBlank()) ? description : null;
        }

        public Level(String label) {
            this(label, null);
        }
    }

    public ScaleQuestion {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("ScaleQuestion text must not be null or blank");
        }
        if (levels == null || levels.size() < 2) {
            throw new IllegalArgumentException("ScaleQuestion requires at least two levels");
        }
        Set<String> seen = new HashSet<>();
        for (Level level : levels) {
            if (level == null) {
                throw new IllegalArgumentException("ScaleQuestion levels must not contain null");
            }
            if (!seen.add(level.label())) {
                throw new IllegalArgumentException("Duplicate ScaleQuestion level label: " + level.label());
            }
        }
        levels = List.copyOf(levels);
    }

    /** Creates an ordinal scale question from bare labels in order (lowest first). */
    public static ScaleQuestion of(String text, String... labels) {
        if (labels == null) {
            throw new IllegalArgumentException("ScaleQuestion labels must not be null");
        }
        return of(text, List.of(labels));
    }

    /** Creates an ordinal scale question from bare labels in order (lowest first). */
    public static ScaleQuestion of(String text, List<String> labels) {
        if (labels == null) {
            throw new IllegalArgumentException("ScaleQuestion labels must not be null");
        }
        Builder builder = builder(text);
        for (String label : labels) {
            builder.level(label);
        }
        return builder.build();
    }

    /** Starts an ordered builder for a {@link ScaleQuestion} (add levels lowest first). */
    public static Builder builder(String text) {
        return new Builder(text);
    }

    /** Fluent builder preserving level order. */
    public static final class Builder {

        private final String text;
        private final List<Level> levels = new ArrayList<>();

        private Builder(String text) {
            this.text = text;
        }

        /** Adds a level with no separate description. */
        public Builder level(String label) {
            return level(label, null);
        }

        /** Adds a level with an optional rubric description. */
        public Builder level(String label, String description) {
            levels.add(new Level(label, description));
            return this;
        }

        public ScaleQuestion build() {
            return new ScaleQuestion(text, levels);
        }
    }
}
