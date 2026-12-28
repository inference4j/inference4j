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

/**
 * Answer to a {@link ChoiceQuestion}.
 *
 * @param choice        key of the highest-probability option
 * @param confidence    probability of {@code choice} in {@code [0, 1]}
 * @param probabilities unmodifiable insertion-ordered map of probabilities per option key
 */
public record ChoiceAnswer(String choice, float confidence, Map<String, Float> probabilities)
        implements DecisionAnswer {

    public ChoiceAnswer {
        if (choice == null || choice.isBlank()) {
            throw new IllegalArgumentException("ChoiceAnswer choice must not be null or blank");
        }
        if (probabilities == null || probabilities.isEmpty()) {
            throw new IllegalArgumentException("ChoiceAnswer probabilities must not be null or empty");
        }
        probabilities = Collections.unmodifiableMap(new LinkedHashMap<>(probabilities));
    }
}
