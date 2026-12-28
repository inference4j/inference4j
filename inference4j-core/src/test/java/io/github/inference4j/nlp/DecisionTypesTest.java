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

import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class DecisionTypesTest {

    @Test
    void choiceQuestionPreservesInsertionOrderAndIsUnmodifiable() {
        ChoiceQuestion q = ChoiceQuestion.builder("Team?")
                .option("z_last", "Last desc")
                .option("a_first")
                .option("m_mid", "Mid desc")
                .build();

        assertThat(q.options().keySet()).containsExactly("z_last", "a_first", "m_mid");
        assertThat(q.options().get("a_first")).isNull();
        assertThatThrownBy(() -> q.options().put("extra", "x"))
                .isInstanceOf(UnsupportedOperationException.class);
    }

    @Test
    void choiceQuestionValidatesInputs() {
        assertThatThrownBy(() -> ChoiceQuestion.of(" ", "a", "b"))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> ChoiceQuestion.of("Pick?", "only_one"))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> ChoiceQuestion.builder("Pick?").option("a").option("a").build())
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> ChoiceQuestion.builder("Pick?").option(" ").option("b").build())
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void yesNoQuestionNormalizesBlankCriteriaToNull() {
        YesNoQuestion q = YesNoQuestion.of("Urgent?", " ", "");
        assertThat(q.yesWhen()).isNull();
        assertThat(q.noWhen()).isNull();
        assertThatThrownBy(() -> YesNoQuestion.of(""))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void scaleQuestionPreservesLevelOrderAndValidatesUniqueLabels() {
        ScaleQuestion q = ScaleQuestion.builder("Urgency?")
                .level("low", "Minor")
                .level("medium")
                .level("high", "Blocked")
                .build();

        assertThat(q.levels()).extracting(ScaleQuestion.Level::label)
                .containsExactly("low", "medium", "high");
        assertThat(q.levels().get(1).description()).isNull();
        assertThatThrownBy(() -> ScaleQuestion.of("Urgency?", "only"))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> ScaleQuestion.of("Urgency?", "low", "low"))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new ScaleQuestion.Level(" "))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void decisionRequestPreservesOrderAndSupportsInstructions() {
        DecisionRequest req = DecisionRequest.builder("Invoice #42")
                .instructions("Follow EU VAT rules.")
                .question("second", YesNoQuestion.of("Refund?"))
                .question("first", ChoiceQuestion.of("Team?", "billing", "support"))
                .build();

        assertThat(req.instructions()).isEqualTo("Follow EU VAT rules.");
        assertThat(req.questions().keySet()).containsExactly("second", "first");
        assertThatThrownBy(() -> req.questions().clear())
                .isInstanceOf(UnsupportedOperationException.class);
        assertThatThrownBy(() -> DecisionRequest.builder(null)
                .question("q", YesNoQuestion.of("Yes?")).build())
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> DecisionRequest.builder("text").build())
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> DecisionRequest.builder("text")
                .question("q", YesNoQuestion.of("A?"))
                .question("q", YesNoQuestion.of("B?"))
                .build())
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void decisionsTypedGettersEnforceExactAnswerType() {
        Map<String, DecisionAnswer> map = new LinkedHashMap<>();
        map.put("c", new ChoiceAnswer("a", 0.7f, Map.of("a", 0.7f, "b", 0.3f)));
        map.put("y", new YesNoAnswer(true, 0.8f, 0.8f));
        map.put("s", new ScaleAnswer(1, "mid", 1.1f, 0.6f, List.of(0.1f, 0.6f, 0.3f)));

        Decisions decisions = new Decisions(map);
        assertThat(decisions.choice("c").choice()).isEqualTo("a");
        assertThat(decisions.yesNo("y").value()).isTrue();
        assertThat(decisions.scale("s").label()).isEqualTo("mid");

        assertThatThrownBy(() -> decisions.get("missing"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("missing");
        assertThatThrownBy(() -> decisions.yesNo("c"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("ChoiceAnswer")
                .hasMessageContaining("YesNoAnswer");
        assertThatThrownBy(() -> decisions.scale("y"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("YesNoAnswer")
                .hasMessageContaining("ScaleAnswer");
        assertThatThrownBy(() -> decisions.choice("s"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("ScaleAnswer")
                .hasMessageContaining("ChoiceAnswer");
    }
}
