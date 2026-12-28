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

import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.micronaut.Inference4jProperties.TaskProperties;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.github.inference4j.vision.ImageClassifier;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PoseDetector;
import io.github.inference4j.vision.TextDetector;
import io.micronaut.context.ApplicationContext;
import io.micronaut.context.BeanContext;
import io.micronaut.context.event.ApplicationEventListener;
import io.micronaut.context.event.StartupEvent;
import jakarta.inject.Singleton;

/**
 * Eagerly initializes enabled core task beans on {@link StartupEvent} when {@code inference4j.warmup=true} or the
 * task's own {@code warmup=true}. Leaves all task beans lazy when warmup is disabled.
 */
@Singleton
public class Inference4jWarmupListener implements ApplicationEventListener<StartupEvent> {

    private final BeanContext beanContext;
    private final Inference4jProperties properties;

    public Inference4jWarmupListener(BeanContext beanContext, Inference4jProperties properties) {
        this.beanContext = beanContext;
        this.properties = properties;
    }

    @Override
    public void onApplicationEvent(StartupEvent event) {
        warmupIfRequested(properties.getNlp().getTextClassifier(), TextClassifier.class);
        warmupIfRequested(properties.getNlp().getTextEmbedder(), TextEmbedder.class);
        warmupIfRequested(properties.getNlp().getSearchReranker(), SearchReranker.class);
        warmupIfRequested(properties.getNlp().getNamedEntityRecognizer(), NamedEntityRecognizer.class);
        warmupIfRequested(properties.getNlp().getPromptInjectionDetector(), PromptInjectionDetector.class);
        warmupIfRequested(properties.getNlp().getZeroShotEntityRecognizer(), ZeroShotEntityRecognizer.class);
        warmupIfRequested(properties.getNlp().getDecisionModel(), DecisionModel.class);

        warmupIfRequested(properties.getVision().getImageClassifier(), ImageClassifier.class);
        warmupIfRequested(properties.getVision().getObjectDetector(), ObjectDetector.class);
        warmupIfRequested(properties.getVision().getPoseDetector(), PoseDetector.class);
        warmupIfRequested(properties.getVision().getTextDetector(), TextDetector.class);

        if (!(beanContext instanceof ApplicationContext appContext)
                || !NotOverriddenByWhisperCondition.isOverriddenByWhisper(appContext)) {
            warmupIfRequested(properties.getAudio().getSpeechRecognizer(), SpeechRecognizer.class);
        }
        warmupIfRequested(properties.getAudio().getVad(), VoiceActivityDetector.class);
        warmupIfRequested(properties.getAudio().getSpeechSynthesizer(), SpeechSynthesizer.class);
    }

    private void warmupIfRequested(TaskProperties task, Class<?> type) {
        if (task.isEnabled() && properties.shouldWarmup(task)) {
            beanContext.findBean(type);
        }
    }
}
