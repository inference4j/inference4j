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

/**
 * Options of one {@link SpeechSynthesizer} call. A {@code null} field takes the synthesizer's default.
 *
 * <pre>{@code
 * tts.synthesize("Good morning.", SpeechOptions.builder().voice("martha").speed(1.1f).build());
 * }</pre>
 *
 * @param voice a voice id or name from {@link SpeechSynthesizer#voices()}, or {@code null}
 * @param speed speaking rate, 1 normal and above 1 faster, or {@code null}
 */
public record SpeechOptions(String voice, Float speed) {

    private static final SpeechOptions DEFAULTS = new SpeechOptions(null, null);

    /**
     * @throws IllegalArgumentException if {@code speed} is not a positive, finite number
     */
    public SpeechOptions {
        if (speed != null && !(speed > 0f && Float.isFinite(speed))) {
            throw new IllegalArgumentException("speed must be a positive number, got " + speed);
        }
    }

    /** Options that take every default of the synthesizer. */
    public static SpeechOptions defaults() {
        return DEFAULTS;
    }

    /** A builder with every field unset. */
    public static Builder builder() {
        return new Builder();
    }

    /** Builder for {@link SpeechOptions}. */
    public static final class Builder {

        private String voice;
        private Float speed;

        private Builder() {
        }

        /** A voice id or name from {@link SpeechSynthesizer#voices()}. Defaults to the synthesizer's voice. */
        public Builder voice(String voice) {
            this.voice = voice;
            return this;
        }

        /**
         * Speaking rate: 1 is normal, above 1 faster, below 1 slower. Defaults to the synthesizer's speed.
         *
         * @throws IllegalArgumentException if {@code speed} is not a positive, finite number
         */
        public Builder speed(float speed) {
            if (!(speed > 0f && Float.isFinite(speed))) {
                throw new IllegalArgumentException("speed must be a positive number, got " + speed);
            }
            this.speed = speed;
            return this;
        }

        public SpeechOptions build() {
            return new SpeechOptions(voice, speed);
        }
    }
}
