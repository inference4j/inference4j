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

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.StreamingChatModel;
import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.langchain4j.Inference4jChatModel;
import io.github.inference4j.langchain4j.Inference4jStreamingChatModel;
import io.micronaut.context.BeanContext;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Isolated factory for optional {@code inference4j-genai} LangChain4j chat model adapters.
 */
@Factory
@Requires(classes = { Inference4jChatModel.class, TextGenerator.class, ChatModel.class })
public class Inference4jLangChain4jGenaiFactory {

    @Singleton
    @Requires(property = "inference4j.langchain4j.chat-model.enabled", value = "true")
    @Requires(missingBeans = ChatModel.class)
    public ChatModel chatModel(BeanContext beanContext, TextGenerator generator) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        return new Inference4jChatModel(generator);
    }

    @Singleton
    @Requires(property = "inference4j.langchain4j.chat-model.enabled", value = "true")
    @Requires(missingBeans = StreamingChatModel.class)
    public StreamingChatModel streamingChatModel(BeanContext beanContext, TextGenerator generator) {
        Inference4jLangChain4jCompatibility.verify(beanContext.getClassLoader());
        return new Inference4jStreamingChatModel(generator);
    }
}
