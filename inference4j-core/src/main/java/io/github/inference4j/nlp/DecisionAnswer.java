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
 * The probability distribution and winning answer returned for a {@link DecisionQuestion}.
 *
 * @see ChoiceAnswer
 * @see YesNoAnswer
 * @see ScaleAnswer
 */
public sealed interface DecisionAnswer permits ChoiceAnswer, YesNoAnswer, ScaleAnswer {

    /** Probability of the winning choice, boolean value, or scale level in {@code [0, 1]}. */
    float confidence();
}
