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

import io.github.inference4j.genai.audio.WhisperSpeechModel;
import io.github.inference4j.genai.nlp.TextGenerator;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import io.github.inference4j.micronaut.Inference4jProperties.TaskProperties;
import io.micronaut.context.BeanContext;
import io.micronaut.context.annotation.Requires;
import io.micronaut.context.event.ApplicationEventListener;
import io.micronaut.context.event.StartupEvent;
import jakarta.inject.Singleton;

/**
 * Eagerly initializes enabled {@code inference4j-genai} task beans on {@link StartupEvent} when warmup is requested.
 */
@Singleton
@Requires(classes = TextGenerator.class)
public class Inference4jGenaiWarmupListener implements ApplicationEventListener<StartupEvent> {

    private final BeanContext beanContext;
    private final Inference4jProperties properties;

    public Inference4jGenaiWarmupListener(BeanContext beanContext, Inference4jProperties properties) {
        this.beanContext = beanContext;
        this.properties = properties;
    }

    @Override
    public void onApplicationEvent(StartupEvent event) {
        warmupIfRequested(properties.getGenai().getTextGenerator(), TextGenerator.class);
        warmupIfRequested(properties.getGenai().getVisionLanguage(), VisionLanguageModel.class);
        warmupIfRequested(properties.getGenai().getWhisper(), WhisperSpeechModel.class);
    }

    private void warmupIfRequested(TaskProperties task, Class<?> type) {
        if (task.isEnabled() && properties.shouldWarmup(task)) {
            beanContext.findBean(type);
        }
    }
}
