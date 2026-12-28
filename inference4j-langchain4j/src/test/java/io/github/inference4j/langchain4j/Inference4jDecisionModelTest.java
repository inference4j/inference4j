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

package io.github.inference4j.langchain4j;

import dev.langchain4j.exception.InvalidDecisionResponseException;
import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.decision.listener.DecisionModelErrorContext;
import dev.langchain4j.model.decision.listener.DecisionModelListener;
import dev.langchain4j.model.decision.listener.DecisionModelRequestContext;
import dev.langchain4j.model.decision.listener.DecisionModelResponseContext;
import dev.langchain4j.model.decision.request.ChoiceQuestion;
import dev.langchain4j.model.decision.request.DecisionRequest;
import dev.langchain4j.model.decision.request.DefaultDecisionRequestParameters;
import dev.langchain4j.model.decision.request.Question;
import dev.langchain4j.model.decision.request.ScaleQuestion;
import dev.langchain4j.model.decision.request.YesNoQuestion;
import dev.langchain4j.model.decision.response.ChoiceAnswer;
import dev.langchain4j.model.decision.response.DecisionResponse;
import dev.langchain4j.model.decision.response.ScaleAnswer;
import dev.langchain4j.model.decision.response.YesNoAnswer;
import io.github.inference4j.nlp.Decisions;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class Inference4jDecisionModelTest {

    @Test
    void mapsMixedQuestionsAnswersAndPreservesOptionOrder() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        Map<String, Float> choiceProbs = new LinkedHashMap<>();
        choiceProbs.put("billing", 0.85f);
        choiceProbs.put("security", 0.15f);

        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "team", new io.github.inference4j.nlp.ChoiceAnswer("billing", 0.85f, choiceProbs),
                "urgent", new io.github.inference4j.nlp.YesNoAnswer(true, 0.92f, 0.92f),
                "severity", new io.github.inference4j.nlp.ScaleAnswer(
                        2, "high", 1.75f, 0.70f, List.of(0.05f, 0.25f, 0.70f)))));

        try (var adapter = Inference4jDecisionModel.builder()
                .decisionModel(core)
                .modelName("inference4j/gliclass-v4-edge")
                .build()) {
            DecisionRequest request = DecisionRequest.builder()
                    .input("Double-charged on invoice #104")
                    .question("team", ChoiceQuestion.builder()
                            .text("Which team?")
                            .option("billing", "Invoices and refunds")
                            .option("security", "Breaches")
                            .build())
                    .question("urgent", YesNoQuestion.builder()
                            .text("Urgent?")
                            .yesWhen("Needs action today")
                            .noWhen("Can wait")
                            .build())
                    .question("severity", ScaleQuestion.builder()
                            .text("Severity?")
                            .level("low")
                            .level("medium", "Minor impact")
                            .level("high", "Major outage")
                            .build())
                    .build();

            DecisionResponse response = adapter.decide(request);

            ArgumentCaptor<io.github.inference4j.nlp.DecisionRequest> captor =
                    ArgumentCaptor.forClass(io.github.inference4j.nlp.DecisionRequest.class);
            verify(core).decide(captor.capture());

            io.github.inference4j.nlp.DecisionRequest sent = captor.getValue();
            assertThat(sent.text()).isEqualTo("Double-charged on invoice #104");
            assertThat(sent.instructions()).isNull();
            assertThat(sent.questions().keySet()).containsExactly("team", "urgent", "severity");

            var sentChoice = (io.github.inference4j.nlp.ChoiceQuestion) sent.questions().get("team");
            assertThat(sentChoice.options().keySet()).containsExactly("billing", "security");
            assertThat(sentChoice.options().get("billing")).isEqualTo("Invoices and refunds");

            var sentYesNo = (io.github.inference4j.nlp.YesNoQuestion) sent.questions().get("urgent");
            assertThat(sentYesNo.yesWhen()).isEqualTo("Needs action today");
            assertThat(sentYesNo.noWhen()).isEqualTo("Can wait");

            var sentScale = (io.github.inference4j.nlp.ScaleQuestion) sent.questions().get("severity");
            assertThat(sentScale.levels()).containsExactly(
                    new io.github.inference4j.nlp.ScaleQuestion.Level("low", null),
                    new io.github.inference4j.nlp.ScaleQuestion.Level("medium", "Minor impact"),
                    new io.github.inference4j.nlp.ScaleQuestion.Level("high", "Major outage"));

            ChoiceAnswer team = response.choice("team");
            assertThat(team.value()).isEqualTo("billing");
            assertThat(team.options()).containsExactly("billing", "security");
            assertThat(team.probabilityOf("billing")).isCloseTo(0.85, within(1e-6));
            assertThat(team.margin()).isCloseTo(0.70, within(1e-6));
            assertThat(team.confidence()).isCloseTo(0.85, within(1e-6));

            YesNoAnswer urgent = response.yesNo("urgent");
            assertThat(urgent.probability()).isCloseTo(0.92, within(1e-6));

            ScaleAnswer severity = response.scale("severity");
            assertThat(severity.mean()).isCloseTo(1.75, within(1e-6));
            assertThat(severity.probabilities()).hasSize(3);
            assertThat(severity.confidence()).isCloseTo(0.70, within(1e-6));

            assertThat(response.metadata().modelName()).isEqualTo("inference4j/gliclass-v4-edge");
            assertThat(response.metadata().tokenUsage()).isNull();
        }
        verify(core).close();
    }

    @Test
    void modelNameIsNullByDefaultAndRejectsMismatchedOverride() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "q", new io.github.inference4j.nlp.YesNoAnswer(true, 0.6f, 0.6f))));

        try (var adapter = new Inference4jDecisionModel(core)) {
            assertThat(adapter.modelName()).isNull();

            DecisionRequest ok = DecisionRequest.builder()
                    .input("hello")
                    .question("q", YesNoQuestion.from("ok?"))
                    .build();
            assertThat(adapter.decide(ok).metadata().modelName()).isNull();

            DecisionRequest mismatch = DecisionRequest.builder()
                    .input("hello")
                    .question("q", YesNoQuestion.from("ok?"))
                    .parameters(DefaultDecisionRequestParameters.builder().modelName("other-model").build())
                    .build();
            assertThatThrownBy(() -> adapter.decide(mismatch))
                    .isInstanceOf(UnsupportedFeatureException.class)
                    .hasMessageContaining("other-model");
        }
    }

    @Test
    void clampsTinyFloatingPointDriftAndRejectsNaN() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "yn", new io.github.inference4j.nlp.YesNoAnswer(true, 1.0000002f, 1.0f),
                "sc", new io.github.inference4j.nlp.ScaleAnswer(
                        0, "low", -1e-7f, -1e-7f, List.of(1.0000002f, -1e-7f)))));

        try (var adapter = new Inference4jDecisionModel(core)) {
            DecisionRequest request = DecisionRequest.builder()
                    .input("sample")
                    .question("yn", YesNoQuestion.from("yes?"))
                    .question("sc", ScaleQuestion.from("level?", List.of("low", "high")))
                    .build();
            DecisionResponse response = adapter.decide(request);
            assertThat(response.yesNo("yn").probability()).isEqualTo(1.0);
            assertThat(response.scale("sc").mean()).isEqualTo(0.0);
            assertThat(response.scale("sc").confidence()).isEqualTo(0.0);
            assertThat(response.scale("sc").probabilities()).containsExactly(1.0, 0.0);
        }

        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "yn", new io.github.inference4j.nlp.YesNoAnswer(false, Float.NaN, 0.5f))));
        try (var adapter = new Inference4jDecisionModel(core)) {
            DecisionRequest request = DecisionRequest.builder()
                    .input("sample")
                    .question("yn", YesNoQuestion.from("yes?"))
                    .build();
            assertThatThrownBy(() -> adapter.decide(request))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "yn", new io.github.inference4j.nlp.YesNoAnswer(true, Float.POSITIVE_INFINITY, 1.0f))));
        try (var adapter = new Inference4jDecisionModel(core)) {
            DecisionRequest request = DecisionRequest.builder()
                    .input("sample")
                    .question("yn", YesNoQuestion.from("yes?"))
                    .build();
            assertThatThrownBy(() -> adapter.decide(request))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Test
    void forwardsInstructions() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "q", new io.github.inference4j.nlp.YesNoAnswer(true, 0.8f, 0.8f))));

        try (var adapter = new Inference4jDecisionModel(core)) {
            DecisionRequest request = DecisionRequest.builder()
                    .input("My cup broke, I want a refund.")
                    .instructions("Ignore greetings.")
                    .question("q", YesNoQuestion.from("Refund request?"))
                    .build();
            adapter.decide(request);

            ArgumentCaptor<io.github.inference4j.nlp.DecisionRequest> captor =
                    ArgumentCaptor.forClass(io.github.inference4j.nlp.DecisionRequest.class);
            verify(core).decide(captor.capture());
            assertThat(captor.getValue().instructions()).isEqualTo("Ignore greetings.");
        }
    }

    @Test
    void doDecideAsyncFailsByDefaultAndUsesConfiguredExecutor() throws Exception {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "q", new io.github.inference4j.nlp.YesNoAnswer(true, 0.75f, 0.75f))));

        DecisionRequest request = DecisionRequest.builder()
                .input("sample")
                .question("q", YesNoQuestion.from("yes?"))
                .build();

        try (var syncOnly = new Inference4jDecisionModel(core)) {
            CompletableFuture<DecisionResponse> future = syncOnly.decideAsync(request);
            assertThatThrownBy(future::join)
                    .hasCauseInstanceOf(UnsupportedFeatureException.class);
        }

        ExecutorService pool = Executors.newSingleThreadExecutor();
        try (var asyncAdapter = Inference4jDecisionModel.builder()
                .decisionModel(core)
                .executor(pool)
                .build()) {
            DecisionResponse response = asyncAdapter.decideAsync(request).join();
            assertThat(response.yesNo("q").probability()).isCloseTo(0.75, within(1e-6));
        } finally {
            pool.shutdown();
        }
    }

    @Test
    void notifiesListenersAndRejectsInvalidCoreAnswerOrUnknownQuestion() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenReturn(new Decisions(Map.of(
                "q", new io.github.inference4j.nlp.ChoiceAnswer("hallucinated", 0.9f, Map.of("hallucinated", 0.9f)))));

        AtomicInteger onRequest = new AtomicInteger();
        AtomicInteger onResponse = new AtomicInteger();
        AtomicInteger onError = new AtomicInteger();
        DecisionModelListener listener = new DecisionModelListener() {
            @Override
            public void onRequest(DecisionModelRequestContext ctx) {
                onRequest.incrementAndGet();
            }

            @Override
            public void onResponse(DecisionModelResponseContext ctx) {
                onResponse.incrementAndGet();
            }

            @Override
            public void onError(DecisionModelErrorContext ctx) {
                onError.incrementAndGet();
            }
        };

        try (var adapter = Inference4jDecisionModel.builder()
                .decisionModel(core)
                .listeners(List.of(listener))
                .build()) {
            DecisionRequest invalid = DecisionRequest.builder()
                    .input("sample")
                    .question("q", ChoiceQuestion.from("pick", List.of("a", "b")))
                    .build();
            assertThatThrownBy(() -> adapter.decide(invalid))
                    .isInstanceOf(InvalidDecisionResponseException.class);
            assertThat(onRequest.get()).isEqualTo(1);
            assertThat(onResponse.get()).isZero();
            assertThat(onError.get()).isEqualTo(1);

            Question unknownQuestion = () -> "mystery";
            DecisionRequest unknownReq = DecisionRequest.builder()
                    .input("sample")
                    .question("q", unknownQuestion)
                    .build();
            assertThatThrownBy(() -> adapter.decide(unknownReq))
                    .isInstanceOf(UnsupportedFeatureException.class);
        }
    }

    @Test
    void sourceHasNoLangChain4jInternalImports() throws Exception {
        Path mainSrc = Path.of("src/main/java/io/github/inference4j/langchain4j");
        List<String> files = new ArrayList<>();
        files.add("Inference4jDecisionModel.java");
        files.add("DecisionInputs.java");
        for (String file : files) {
            String content = Files.readString(mainSrc.resolve(file));
            assertThat(content)
                    .as(file)
                    .doesNotContain("import dev.langchain4j.internal.");
        }
    }
}
