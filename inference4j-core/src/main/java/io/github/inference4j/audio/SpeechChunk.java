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

import io.github.inference4j.preprocessing.audio.AudioData;

import java.util.Objects;

/**
 * One chunk of streamed speech, from {@link SpeechSynthesizer#synthesize(String, SpeechOptions,
 * java.util.function.Consumer)}.
 *
 * @param index    the chunk's position, from 0
 * @param text     the sentences the chunk speaks, as the phonemizer normalized them ("1903" reads
 *                 "nineteen oh-three"); a sentence too long for one chunk appears in each of its chunks
 * @param phonemes the phonemes the model was given, useful to find why a word sounds wrong
 * @param audio    the chunk's audio, without the silence the synthesizer puts between chunks
 */
public record SpeechChunk(int index, String text, String phonemes, AudioData audio) {

    public SpeechChunk {
        Objects.requireNonNull(text, "text");
        Objects.requireNonNull(phonemes, "phonemes");
        Objects.requireNonNull(audio, "audio");
    }
}
