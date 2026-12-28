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

/**
 * A binary yes/no question with optional positive and negative criteria descriptions.
 *
 * @param text    non-blank question text
 * @param yesWhen optional description of when the answer is {@code true} (defaults to {@code "yes"})
 * @param noWhen  optional description of when the answer is {@code false} (defaults to {@code "no"})
 */
public record YesNoQuestion(String text, String yesWhen, String noWhen) implements DecisionQuestion {

    public YesNoQuestion {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("YesNoQuestion text must not be null or blank");
        }
        yesWhen = (yesWhen != null && !yesWhen.isBlank()) ? yesWhen : null;
        noWhen = (noWhen != null && !noWhen.isBlank()) ? noWhen : null;
    }

    /** Creates a yes/no question using default {@code "yes"} / {@code "no"} criteria. */
    public static YesNoQuestion of(String text) {
        return new YesNoQuestion(text, null, null);
    }

    /** Creates a yes/no question with explicit criteria descriptions. */
    public static YesNoQuestion of(String text, String yesWhen, String noWhen) {
        return new YesNoQuestion(text, yesWhen, noWhen);
    }

    /** Starts a fluent builder for a {@link YesNoQuestion}. */
    public static Builder builder(String text) {
        return new Builder(text);
    }

    /** Fluent builder for {@link YesNoQuestion}. */
    public static final class Builder {

        private final String text;
        private String yesWhen;
        private String noWhen;

        private Builder(String text) {
            this.text = text;
        }

        public Builder yesWhen(String yesWhen) {
            this.yesWhen = yesWhen;
            return this;
        }

        public Builder noWhen(String noWhen) {
            this.noWhen = noWhen;
            return this;
        }

        public YesNoQuestion build() {
            return new YesNoQuestion(text, yesWhen, noWhen);
        }
    }
}
