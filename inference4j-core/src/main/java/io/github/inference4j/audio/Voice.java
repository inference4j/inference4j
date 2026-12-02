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

package io.github.inference4j.audio;

import java.util.Locale;
import java.util.Objects;

/**
 * A voice of a {@link SpeechSynthesizer}.
 *
 * @param id          the identifier to pass to {@link SpeechOptions#voice()} ("eleanor")
 * @param name        a display name ("Eleanor")
 * @param description the model vendor's description ("Somber historian (female)"); empty when there is none
 * @param locale      the language and accent the voice speaks ({@code en-US})
 */
public record Voice(String id, String name, String description, Locale locale) {

    public Voice {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(description, "description");
        Objects.requireNonNull(locale, "locale");
    }
}
