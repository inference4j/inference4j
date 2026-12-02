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
package io.github.inference4j.genai.nlp;

import io.github.inference4j.genai.ModelSources;
import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Checks that {@code temperature} decides between greedy decoding and sampling, whatever the model's
 * {@code genai_config.json} says about {@code do_sample}.
 */
class DecodingModeModelTest {

    private static final String PROMPT = "Write a short poem about the sea.";

    @Test
    void zeroTemperatureIsGreedyOnAModelThatSamplesByDefault() {
        // qwen3-0.6b ships do_sample: true
        try (var gen = TextGenerator.builder().model(ModelSources.qwen3_0_6B())
                .temperature(0).maxNewTokens(40).intraOpThreads(4).build()) {
            Set<String> answers = new HashSet<>();
            for (int i = 0; i < 3; i++) {
                answers.add(gen.generate(PROMPT).text());
            }
            assertThat(answers).hasSize(1);
        }
    }

    @Test
    void positiveTemperatureSamplesOnAModelThatIsGreedyByDefault() {
        // phi-4-mini-instruct ships do_sample: false
        try (var gen = TextGenerator.builder().model(ModelSources.phi4Mini())
                .temperature(1.0).maxNewTokens(40).intraOpThreads(4).build()) {
            Set<String> answers = new HashSet<>();
            for (int i = 0; i < 3; i++) {
                answers.add(gen.generate(PROMPT).text());
            }
            assertThat(answers).hasSizeGreaterThan(1);
        }
    }
}
