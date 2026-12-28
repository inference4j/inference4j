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
package io.github.inference4j.micronaut;

import java.util.List;
import java.util.Map;

import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.segment.TextSegmentTransformer;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.scoring.ScoringModel;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.langchain4j.Inference4jAudioDocumentParser;
import io.github.inference4j.langchain4j.Inference4jOcrDocumentParser;
import io.github.inference4j.langchain4j.Inference4jPiiRedactor;
import io.github.inference4j.langchain4j.Inference4jPromptInjectionGuardrail;
import io.github.inference4j.langchain4j.Inference4jScoringModel;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.micronaut.context.ApplicationContext;
import io.micronaut.context.annotation.Bean;
import io.micronaut.inject.qualifiers.Qualifiers;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;

class Inference4jLangChain4jFactoryTest {

    @Test
    void noAdaptersWhenDisabled() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.containsBean(EmbeddingModel.class)).isFalse();
            assertThat(ctx.containsBean(ScoringModel.class)).isFalse();
            assertThat(ctx.containsBean(Inference4jPromptInjectionGuardrail.class)).isFalse();
            assertThat(ctx.containsBean(Inference4jPiiRedactor.class)).isFalse();
            assertThat(ctx.containsBean(TextSegmentTransformer.class)).isFalse();
            assertThat(ctx.containsBean(Inference4jAudioDocumentParser.class)).isFalse();
            assertThat(ctx.containsBean(Inference4jOcrDocumentParser.class)).isFalse();
            assertThat(ctx.containsBean(ChatModel.class)).isFalse();
            assertThat(ctx.containsBean(StreamingChatModel.class)).isFalse();
        }
    }

    @Test
    void wiresScoringGuardrailPiiAudioAndChatAdapters() {
        SearchReranker reranker = mock(SearchReranker.class);
        PromptInjectionDetector injection = mock(PromptInjectionDetector.class);
        ZeroShotEntityRecognizer zeroShot = mock(ZeroShotEntityRecognizer.class);
        SpeechRecognizer speech = mock(SpeechRecognizer.class);
        TextGenerator generator = mock(TextGenerator.class);

        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of(
                        "inference4j.langchain4j.scoring-model.enabled", true,
                        "inference4j.langchain4j.prompt-injection-guardrail.enabled", true,
                        "inference4j.langchain4j.pii-redactor.enabled", true,
                        "inference4j.langchain4j.pii-redactor.labels", List.of("person", "email"),
                        "inference4j.langchain4j.audio-document-parser.enabled", true,
                        "inference4j.langchain4j.chat-model.enabled", true))
                .singletons(reranker, injection, zeroShot, speech, generator)
                .start()) {
            assertThat(ctx.getBean(ScoringModel.class)).isInstanceOf(Inference4jScoringModel.class);
            assertThat(ctx.getBean(Inference4jPromptInjectionGuardrail.class)).isNotNull();
            assertThat(ctx.getBean(Inference4jPiiRedactor.class)).isNotNull();
            assertThat(ctx.getBean(TextSegmentTransformer.class)).isNotNull();
            assertThat(ctx.getBean(DocumentParser.class, Qualifiers.byName("inference4j-audio")))
                    .isInstanceOf(Inference4jAudioDocumentParser.class);
            assertThat(ctx.getBean(ChatModel.class)).isNotNull();
            assertThat(ctx.getBean(StreamingChatModel.class)).isNotNull();
        }
    }

    @Test
    void piiRedactorSupportsNamedEntityRecognizerSource() {
        NamedEntityRecognizer ner = mock(NamedEntityRecognizer.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of(
                        "inference4j.langchain4j.pii-redactor.enabled", true,
                        "inference4j.langchain4j.pii-redactor.source", "named-entity-recognizer"))
                .singletons(ner)
                .start()) {
            assertThat(ctx.getBean(Inference4jPiiRedactor.class)).isNotNull();
            assertThat(ctx.getBean(TextSegmentTransformer.class)).isNotNull();
        }
    }

    @Test
    void embeddingModelRequiresModelIdWhenUnset() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.langchain4j.embedding-model.enabled", true))) {
            assertThatThrownBy(() -> ctx.getBean(EmbeddingModel.class))
                    .hasStackTraceContaining("inference4j.langchain4j.embedding-model.model-id");
        }
    }

    @Test
    void ocrDocumentParserBeanDefinitionIsIsolatedAndClosesPipeline() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.langchain4j.ocr-document-parser.enabled", true))) {
            var definition = ctx.getBeanDefinition(
                    Inference4jOcrDocumentParser.class, Qualifiers.byName("inference4j-ocr"));
            assertThat(definition.stringValue(Bean.class, "preDestroy")).contains("close");
            assertThat(ctx.getActiveBeanRegistrations(Inference4jOcrDocumentParser.class)).isEmpty();
        }
    }

    @Test
    void compatibilityCheckRejectsOldLangChain4jAndOldOrt() {
        ClassLoader hidingEmbeddingRequest = filteringLoader(
                Inference4jLangChain4jCompatibility.EMBEDDING_REQUEST_CLASS);
        assertThatThrownBy(() -> Inference4jLangChain4jCompatibility.verify(hidingEmbeddingRequest))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("1.21.0");

        ClassLoader hidingOrtEp = filteringLoader(Inference4jLangChain4jCompatibility.ORT_EP_CALLBACK_CLASS);
        assertThatThrownBy(() -> Inference4jLangChain4jCompatibility.verify(hidingOrtEp))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("1.32.0");

        assertThatThrownBy(() -> Inference4jLangChain4jFactory.parseInputType("invalid"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("QUERY, DOCUMENT");
    }

    private static ClassLoader filteringLoader(String hiddenClass) {
        return new ClassLoader(Inference4jLangChain4jFactoryTest.class.getClassLoader()) {
            @Override
            protected Class<?> loadClass(String name, boolean resolve) throws ClassNotFoundException {
                if (hiddenClass.equals(name)) {
                    throw new ClassNotFoundException(name);
                }
                return super.loadClass(name, resolve);
            }
        };
    }
}
