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
import java.util.List;
import java.util.Map;

/**
 * A single-select categorical question with at least two candidate options.
 *
 * <p>Each entry in {@link #options()} maps a stable option key to an optional description (may be {@code null}
 * or blank, in which case the key itself is used as the label text). Option order is preserved using a
 * {@link LinkedHashMap}. Avoid passing {@code Map.of(...)} because its iteration order is randomized; prefer
 * {@link #builder(String)} or {@link #of(String, String...)}.
 *
 * @param text    non-blank question text
 * @param options insertion-ordered map of at least two option keys to optional descriptions
 */
public record ChoiceQuestion(String text, Map<String, String> options) implements DecisionQuestion {

    public ChoiceQuestion {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("ChoiceQuestion text must not be null or blank");
        }
        if (options == null || options.size() < 2) {
            throw new IllegalArgumentException("ChoiceQuestion requires at least two options");
        }
        Map<String, String> copy = new LinkedHashMap<>();
        for (Map.Entry<String, String> entry : options.entrySet()) {
            String key = entry.getKey();
            if (key == null || key.isBlank()) {
                throw new IllegalArgumentException("ChoiceQuestion option keys must not be null or blank");
            }
            copy.put(key, entry.getValue());
        }
        options = Collections.unmodifiableMap(copy);
    }

    /** Creates a choice question with bare option labels (no separate descriptions). */
    public static ChoiceQuestion of(String text, String... labels) {
        if (labels == null) {
            throw new IllegalArgumentException("ChoiceQuestion labels must not be null");
        }
        return of(text, List.of(labels));
    }

    /** Creates a choice question with bare option labels (no separate descriptions). */
    public static ChoiceQuestion of(String text, List<String> labels) {
        if (labels == null) {
            throw new IllegalArgumentException("ChoiceQuestion labels must not be null");
        }
        Builder builder = builder(text);
        for (String label : labels) {
            builder.option(label);
        }
        return builder.build();
    }

    /** Starts an insertion-ordered builder for a {@link ChoiceQuestion}. */
    public static Builder builder(String text) {
        return new Builder(text);
    }

    /** Fluent builder preserving option insertion order. */
    public static final class Builder {

        private final String text;
        private final Map<String, String> options = new LinkedHashMap<>();

        private Builder(String text) {
            this.text = text;
        }

        /** Adds an option with no separate description (the key itself is used as the label). */
        public Builder option(String key) {
            return option(key, null);
        }

        /** Adds an option with an optional description. */
        public Builder option(String key, String description) {
            if (key == null || key.isBlank()) {
                throw new IllegalArgumentException("ChoiceQuestion option key must not be null or blank");
            }
            if (options.containsKey(key)) {
                throw new IllegalArgumentException("Duplicate ChoiceQuestion option key: " + key);
            }
            options.put(key, description);
            return this;
        }

        public ChoiceQuestion build() {
            return new ChoiceQuestion(text, options);
        }
    }
}
