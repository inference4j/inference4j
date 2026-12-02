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

package io.github.inference4j.generation;

import io.github.inference4j.model.ModelSource;

/**
 * Bundles a {@link ModelSource} with the model's {@link ChatTemplate} and, optionally, the maximum sequence length
 * that suits it.
 *
 * @param modelSource      resolves and downloads model files
 * @param chatTemplate     formats user messages into the model's expected prompt format
 * @param defaultMaxLength the maximum sequence length a task uses for this model when none is set on its builder,
 *                         or {@code 0} to keep the task's own default. The key/value cache is reserved for the full
 *                         length on every call, so a model whose prompts are short can use a smaller default
 * @see ChatTemplate
 */
public record GenerativeModel(ModelSource modelSource, ChatTemplate chatTemplate, int defaultMaxLength) {

    public GenerativeModel {
        if (defaultMaxLength < 0) {
            throw new IllegalArgumentException("defaultMaxLength must be 0 or more");
        }
    }

    /**
     * A model that keeps each task's own default maximum sequence length.
     *
     * @param modelSource  resolves and downloads model files
     * @param chatTemplate formats user messages into the model's expected prompt format
     */
    public GenerativeModel(ModelSource modelSource, ChatTemplate chatTemplate) {
        this(modelSource, chatTemplate, 0);
    }
}
