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

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.ChatRequestOptions;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.router.DecisionModelChatModelRouter;
import dev.langchain4j.model.chat.router.RoutingChatModel;
import dev.langchain4j.model.scoring.DecisionScoringModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.DecisionModelQueryRouter;
import dev.langchain4j.service.V;
import dev.langchain4j.service.decision.Decide;
import dev.langchain4j.service.decision.DecisionServices;
import io.github.inference4j.nlp.ChoiceAnswer;
import io.github.inference4j.nlp.DecisionAnswer;
import io.github.inference4j.nlp.DecisionRequest;
import io.github.inference4j.nlp.Decisions;
import io.github.inference4j.nlp.YesNoAnswer;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class Inference4jDecisionModelConsumersTest {

    enum Team {
        BILLING,
        SUPPORT
    }

    interface TicketRouter {
        @Decide("Which team should handle this ticket?")
        Team route(@V("ticket") String ticket);
    }

    @Test
    void worksWithDecisionServices() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenAnswer(invocation -> {
            DecisionRequest req = invocation.getArgument(0);
            String qid = req.questions().keySet().iterator().next();
            assertThat(req.text()).contains("refund");
            return new Decisions(Map.of(qid, new ChoiceAnswer("BILLING", 0.9f, Map.of("BILLING", 0.9f, "SUPPORT", 0.1f))));
        });

        try (var adapter = new Inference4jDecisionModel(core)) {
            TicketRouter router = DecisionServices.builder(TicketRouter.class)
                    .decisionModel(adapter)
                    .build();
            assertThat(router.route("I want a refund")).isEqualTo(Team.BILLING);
        }
    }

    @Test
    void worksWithDecisionModelQueryRouter() {
        ContentRetriever billingRetriever = mock(ContentRetriever.class);
        ContentRetriever techRetriever = mock(ContentRetriever.class);
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenAnswer(invocation -> {
            DecisionRequest req = invocation.getArgument(0);
            Map<String, DecisionAnswer> answers = new LinkedHashMap<>();
            req.questions().forEach((id, q) -> {
                boolean match = q.text().toLowerCase().contains("invoice") || id.toLowerCase().contains("billing");
                answers.put(id, new YesNoAnswer(match, match ? 0.95f : 0.05f, 0.95f));
            });
            return new Decisions(answers);
        });

        try (var adapter = new Inference4jDecisionModel(core)) {
            Map<ContentRetriever, String> retrievers = new LinkedHashMap<>();
            retrievers.put(billingRetriever, "Invoices, billing and refunds");
            retrievers.put(techRetriever, "API errors and SDK setup");
            var router = DecisionModelQueryRouter.builder()
                    .decisionModel(adapter)
                    .retrieverToDescription(retrievers)
                    .build();
            assertThat(router.route(Query.from("Where is my invoice?"))).containsExactly(billingRetriever);
        }
    }

    @Test
    void worksWithDecisionModelChatModelRouter() {
        ChatModel fastModel = mock(ChatModel.class);
        ChatModel reasoningModel = mock(ChatModel.class);
        when(fastModel.chat(any(ChatRequest.class), any(ChatRequestOptions.class)))
                .thenReturn(ChatResponse.builder().aiMessage(AiMessage.from("hi-from-fast")).build());
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenAnswer(invocation -> {
            DecisionRequest req = invocation.getArgument(0);
            String qid = req.questions().keySet().iterator().next();
            var choice = (io.github.inference4j.nlp.ChoiceQuestion) req.questions().get(qid);
            String pick = choice.options().keySet().iterator().next();
            assertThat(req.text()).contains("\"role\":\"user\"");
            return new Decisions(Map.of(qid, new ChoiceAnswer(pick, 0.85f, Map.of(pick, 0.85f))));
        });

        try (var adapter = new Inference4jDecisionModel(core)) {
            ChatModel routed = RoutingChatModel.builder()
                    .route("fast", "Simple greetings", fastModel)
                    .route("reasoning", "Multi-step proofs", reasoningModel)
                    .router(new DecisionModelChatModelRouter(adapter))
                    .defaultRoute("reasoning")
                    .build();
            assertThat(routed.chat(List.of(UserMessage.from("Hi there"))).aiMessage().text())
                    .isEqualTo("hi-from-fast");
        }
    }

    @Test
    void worksWithDecisionScoringModel() {
        io.github.inference4j.nlp.DecisionModel core = mock(io.github.inference4j.nlp.DecisionModel.class);
        when(core.decide(any())).thenAnswer(invocation -> {
            DecisionRequest req = invocation.getArgument(0);
            Map<String, DecisionAnswer> answers = new LinkedHashMap<>();
            req.questions().keySet().forEach(id -> answers.put(id, new YesNoAnswer(true, 0.8f, 0.8f)));
            return new Decisions(answers);
        });

        try (var adapter = new Inference4jDecisionModel(core)) {
            var scoring = new DecisionScoringModel(adapter);
            assertThat(scoring.score("Refund policy", "refunds").content()).isCloseTo(0.8, org.assertj.core.api.Assertions.within(1e-6));
        }
    }
}
