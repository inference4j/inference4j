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

import io.github.inference4j.InferenceTask;
import io.github.inference4j.preprocessing.audio.AudioData;

import java.util.List;
import java.util.function.Consumer;

/**
 * Turns text into speech.
 *
 * <pre>{@code
 * try (SpeechSynthesizer tts = KittenSynthesizer.builder().build()) {
 *     AudioWriter.write(tts.synthesize("Hello from inference4j."), Path.of("hello.wav"));
 * }
 * }</pre>
 *
 * <p>Long text is cut into chunks at sentence ends, each synthesized on its own; {@link #synthesize(String)}
 * joins them, and {@link #synthesize(String, SpeechOptions, Consumer)} hands each one over as soon as it is ready,
 * so playback can start before the whole text is spoken. Both give the same chunks.
 *
 * <p>Implementations are thread-safe and meant to be shared.
 *
 * @see KittenSynthesizer
 */
public interface SpeechSynthesizer extends InferenceTask<String, AudioData> {

    /**
     * Synthesizes text with the synthesizer's default voice and speed.
     *
     * @param text the text to speak
     * @return mono audio; empty when the text has nothing to say
     */
    AudioData synthesize(String text);

    /**
     * Synthesizes text with the given options.
     *
     * @param text    the text to speak
     * @param options voice and speed; {@code null} fields take the synthesizer's defaults
     * @return mono audio; empty when the text has nothing to say
     * @throws IllegalArgumentException if the voice is not one of {@link #voices()}
     */
    AudioData synthesize(String text, SpeechOptions options);

    /**
     * Synthesizes text chunk by chunk (sentences, packed up to the model's input limit), handing each chunk to
     * {@code listener} as soon as it is ready, on the calling thread. Returns once the last chunk is delivered.
     * Joined with the synthesizer's silence between them, the chunks make up what
     * {@link #synthesize(String, SpeechOptions)} returns.
     *
     * @param text     the text to speak
     * @param options  voice and speed; {@code null} fields take the synthesizer's defaults
     * @param listener receives each chunk, in order
     * @throws IllegalArgumentException if the voice is not one of {@link #voices()}
     */
    void synthesize(String text, SpeechOptions options, Consumer<SpeechChunk> listener);

    /**
     * The voices this synthesizer accepts in {@link SpeechOptions#voice()}.
     *
     * @return the voices, unmodifiable
     */
    List<Voice> voices();

    @Override
    default AudioData run(String text) {
        return synthesize(text);
    }

    @Override
    void close();
}
