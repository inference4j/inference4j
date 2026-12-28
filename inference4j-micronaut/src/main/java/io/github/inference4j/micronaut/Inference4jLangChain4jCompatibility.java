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

import io.micronaut.core.reflect.ClassUtils;

/**
 * Runtime compatibility checks for optional {@code inference4j-langchain4j} integration.
 *
 * <p>Micronaut 4's {@code micronaut-langchain4j:1.3.x} BOM pins {@code dev.langchain4j:1.5.0}, whereas
 * {@code inference4j-langchain4j} requires {@code langchain4j-core >= 1.21.0} and {@code onnxruntime >= 1.32.0}.
 */
final class Inference4jLangChain4jCompatibility {

    static final String EMBEDDING_REQUEST_CLASS = "dev.langchain4j.model.embedding.request.EmbeddingRequest";
    static final String INVOCATION_CONTEXT_CLASS = "dev.langchain4j.invocation.InvocationContext";
    static final String ORT_EP_CALLBACK_CLASS = "ai.onnxruntime.OrtSession$SessionOptions$EpContextDataReadCallback";

    private Inference4jLangChain4jCompatibility() {
    }

    static void verify(ClassLoader classLoader) {
        if (!ClassUtils.isPresent(EMBEDDING_REQUEST_CLASS, classLoader)
                || !hasOriginalUserMessageMethod(classLoader)) {
            throw new IllegalStateException(
                    "inference4j-langchain4j requires dev.langchain4j:langchain4j-core >= 1.21.0 "
                            + "(note: micronaut-langchain4j 1.3.x in the Micronaut 4 BOM pins 1.5.0). "
                            + "Declare dev.langchain4j:langchain4j-core:1.23.0 (or newer) directly in your build.");
        }
        if (!ClassUtils.isPresent(ORT_EP_CALLBACK_CLASS, classLoader)) {
            throw new IllegalStateException(
                    "inference4j requires com.microsoft.onnxruntime:onnxruntime >= 1.32.0. "
                            + "Align your dependency version if a LangChain4j artifact downgraded onnxruntime.");
        }
    }

    private static boolean hasOriginalUserMessageMethod(ClassLoader classLoader) {
        try {
            Class<?> contextClass = Class.forName(INVOCATION_CONTEXT_CLASS, false, classLoader);
            contextClass.getMethod("originalUserMessage");
            return true;
        } catch (ClassNotFoundException | NoSuchMethodException ex) {
            return false;
        }
    }
}
