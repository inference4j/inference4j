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

import io.micronaut.context.ApplicationContext;
import io.micronaut.context.condition.Condition;
import io.micronaut.context.condition.ConditionContext;
import io.micronaut.core.reflect.ClassUtils;

/**
 * Matches unless {@code inference4j.genai.whisper.enabled=true} and {@code WhisperSpeechModel} is present on the
 * classpath, allowing Whisper to replace {@code Wav2Vec2Recognizer} as the {@code SpeechRecognizer} bean without
 * requiring a hard dependency on {@code inference4j-genai}.
 */
class NotOverriddenByWhisperCondition implements Condition {

    private static final String WHISPER_ENABLED_PROPERTY = "inference4j.genai.whisper.enabled";
    private static final String WHISPER_CLASS = "io.github.inference4j.genai.audio.WhisperSpeechModel";

    @Override
    public boolean matches(ConditionContext context) {
        if (!(context.getBeanContext() instanceof ApplicationContext appContext)) {
            return true;
        }
        return !isOverriddenByWhisper(appContext);
    }

    static boolean isOverriddenByWhisper(ApplicationContext appContext) {
        boolean whisperEnabled = appContext.getEnvironment()
                .getProperty(WHISPER_ENABLED_PROPERTY, Boolean.class, false);
        if (!whisperEnabled) {
            return false;
        }
        return ClassUtils.isPresent(WHISPER_CLASS, appContext.getClassLoader());
    }
}
