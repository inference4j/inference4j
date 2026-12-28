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

import java.util.List;

/**
 * Answer to a {@link ScaleQuestion}.
 *
 * @param index         zero-based index of the highest-probability level
 * @param label         label of the winning level
 * @param expectedScore probability-weighted expected level index {@code sum(i * p_i)} in {@code [0, K-1]}
 * @param confidence    probability of the winning level in {@code [0, 1]}
 * @param probabilities unmodifiable list of probabilities aligned with {@link ScaleQuestion#levels()}
 */
public record ScaleAnswer(int index, String label, float expectedScore, float confidence, List<Float> probabilities)
        implements DecisionAnswer {

    public ScaleAnswer {
        if (label == null || label.isBlank()) {
            throw new IllegalArgumentException("ScaleAnswer label must not be null or blank");
        }
        if (probabilities == null || index < 0 || index >= probabilities.size()) {
            throw new IllegalArgumentException("ScaleAnswer index out of bounds for probabilities");
        }
        probabilities = List.copyOf(probabilities);
    }
}
