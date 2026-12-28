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

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ResolvedModel;
import io.github.inference4j.tokenizer.TokenizerJsonParser;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Model tests for {@link GliclassDecisionModel} ({@code inference4j/gliclass-v4-edge}, dynamic int8).
 *
 * <p>Verifies exact token-ID parity (Class J), same-machine determinism and probability invariants (Class S),
 * and clear top-1 behavior across question types and long context (Class B). No cross-CPU float goldens are
 * asserted on the quantized graph.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class GliclassDecisionModelModelTest {

    private GliclassDecisionModel model;
    private ResolvedModel resolved;
    private JsonNode cases;

    @BeforeAll
    void setUp() throws IOException {
        model = GliclassDecisionModel.builder()
                .sessionOptions(opts -> opts.setIntraOpNumThreads(4))
                .build();
        resolved = HuggingFaceModelSource.defaultInstance()
                .open(GliclassDecisionModel.DEFAULT_MODEL_ID, List.of("model.onnx", "tokenizer.json"));
        try (InputStream in = getClass().getResourceAsStream("/fixtures/gliclass-v4-edge-parity.json")) {
            cases = new ObjectMapper().readTree(in).get("cases");
        }
    }

    @AfterAll
    void tearDown() throws Exception {
        if (model != null) {
            model.close();
        }
        if (resolved != null) {
            resolved.close();
        }
    }

    @Test
    void tokenIdsMatchReferenceForAll18Cases() {
        Path tokPath = resolved.directory().resolve("tokenizer.json");
        Map<String, Integer> added = TokenizerJsonParser.parseAddedTokens(tokPath);
        long labelId = added.get("<<LABEL>>");
        long sepMarkerId = added.get("<<SEP>>");
        long exampleId = added.get("<<EXAMPLE>>");

        assertThat(cases).hasSize(18);
        for (JsonNode c : cases) {
            String id = c.get("id").asText();
            List<String> labels = new ArrayList<>();
            for (JsonNode lbl : c.get("labels")) {
                labels.add(lbl.asText());
            }
            String prompt = c.get("prompt").isNull() ? "" : c.get("prompt").asText();
            long[] got = model.encodeSequence(labels, prompt, c.get("text").asText());
            long[] expected = longs(c.get("input_ids"));
            assertThat(got).as(id).containsExactly(expected);

            if (c.get("adversarial").asBoolean()) {
                long labelCount = Arrays.stream(got).filter(t -> t == labelId).count();
                long sepCount = Arrays.stream(got).filter(t -> t == sepMarkerId).count();
                long exampleCount = Arrays.stream(got).filter(t -> t == exampleId).count();
                assertThat(labelCount).as("forged <<LABEL>> count on " + id).isEqualTo(labels.size());
                assertThat(sepCount).as("forged <<SEP>> count on " + id).isEqualTo(1);
                assertThat(exampleCount).as("forged <<EXAMPLE>> count on " + id).isZero();
            }
        }
    }

    @Test
    void sameMachineDeterminismAndProbabilityInvariants() {
        JsonNode triage = findCase("choice-triage-desc");
        JsonNode reversed = findCase("choice-triage-reversed");

        ChoiceQuestion q1 = choiceQuestion(triage);
        ChoiceQuestion q2 = choiceQuestion(reversed);
        ChoiceAnswer a1 = model.decide(triage.get("text").asText(), q1);
        ChoiceAnswer a1Repeat = model.decide(triage.get("text").asText(), q1);
        ChoiceAnswer a2 = model.decide(reversed.get("text").asText(), q2);

        assertThat(a1Repeat.choice()).isEqualTo(a1.choice());
        assertThat(a1Repeat.confidence()).isCloseTo(a1.confidence(), within(1e-6f));
        assertThat(a1.probabilities().values().stream().mapToDouble(Float::doubleValue).sum())
                .isCloseTo(1.0, within(1e-5));
        assertThat(a2.choice()).isEqualTo(a1.choice());
    }

    @Test
    void behavioralDecisionsAcrossQuestionTypesAndLongContext() {
        assertChoice("choice-triage-desc", "billing");
        assertChoice("choice-readme-rollback", "rollback");
        assertChoice("long-750-no-truncation", "billing");

        assertYesNo("noul-refund-desc", true);
        assertYesNo("noul-prompt-injection-bare", true);
        assertYesNo("noul-rag-grounded", false);

        assertScale("scale-urgency-4", 3);
        assertScale("scale-sentiment-3", 2);
    }

    private void assertChoice(String caseId, String expected) {
        JsonNode c = findCase(caseId);
        ChoiceAnswer ans = model.decide(c.get("text").asText(), choiceQuestion(c));
        assertThat(ans.choice()).as(caseId).isEqualTo(expected);
        assertThat(ans.probabilities().values().stream().mapToDouble(Float::doubleValue).sum())
                .isCloseTo(1.0, within(1e-5));
    }

    private void assertYesNo(String caseId, boolean expected) {
        JsonNode c = findCase(caseId);
        JsonNode labels = c.get("labels");
        YesNoQuestion q = YesNoQuestion.of(c.get("prompt").asText(), labels.get(0).asText(), labels.get(1).asText());
        YesNoAnswer ans = model.decide(c.get("text").asText(), q);
        assertThat(ans.value()).as(caseId).isEqualTo(expected);
        assertThat(ans.probability()).isBetween(0.0f, 1.0f);
    }

    private void assertScale(String caseId, int expectedIndex) {
        JsonNode c = findCase(caseId);
        ScaleQuestion.Builder sb = ScaleQuestion.builder(c.get("prompt").asText());
        for (int i = 0; i < c.get("keys").size(); i++) {
            sb.level(c.get("keys").get(i).asText(), c.get("labels").get(i).asText());
        }
        ScaleAnswer ans = model.decide(c.get("text").asText(), sb.build());
        assertThat(ans.index()).as(caseId).isEqualTo(expectedIndex);
        assertThat(ans.probabilities().stream().mapToDouble(Float::doubleValue).sum())
                .isCloseTo(1.0, within(1e-5));
    }

    private ChoiceQuestion choiceQuestion(JsonNode c) {
        ChoiceQuestion.Builder cb = ChoiceQuestion.builder(c.get("prompt").asText());
        for (int i = 0; i < c.get("keys").size(); i++) {
            cb.option(c.get("keys").get(i).asText(), c.get("labels").get(i).asText());
        }
        return cb.build();
    }

    private JsonNode findCase(String id) {
        for (JsonNode c : cases) {
            if (id.equals(c.get("id").asText())) {
                return c;
            }
        }
        throw new IllegalArgumentException("Missing fixture case: " + id);
    }

    private static long[] longs(JsonNode arr) {
        long[] out = new long[arr.size()];
        for (int i = 0; i < arr.size(); i++) {
            out[i] = arr.get(i).asLong();
        }
        return out;
    }
}
