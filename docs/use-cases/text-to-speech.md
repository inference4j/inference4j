# Text-to-Speech

Turn English text into speech, on CPU, with no Python and no espeak-ng. A `SpeechSynthesizer` returns mono audio at
24 kHz as `AudioData`, which `AudioWriter` saves as a WAV file or turns into bytes for an HTTP response.

Typical uses: reading answers aloud in a voice assistant, accessibility features, spoken notifications and alerts,
and audio versions of articles or reports.

!!! note "English only"
    Both models speak English with American pronunciation. The text goes through `EnglishPhonemizer`, which writes
    US English phonemes. Kokoro's British voices (`bf_*`, `bm_*`) keep their British timbre but speak American
    pronunciations.

## Quick example

```java
try (SpeechSynthesizer tts = KittenSynthesizer.builder().build()) {
    AudioWriter.write(tts.synthesize("Marie Curie won two Nobel prizes."), Path.of("curie.wav"));
}
```

The first call downloads the model (17 MB) and the phonemizer files from Hugging Face; later runs load them from
the [model cache](../guides/model-loading.md).

## Choose a model

| Wrapper | Model | Size | Voices | Output | Real-time factor* |
|---------|-------|------|--------|--------|-------------------|
| `KittenSynthesizer` (`nano()`, default) | [Kitten TTS 2 nano](https://huggingface.co/inference4j/kitten-tts-2-nano-en) | 17 MB | 10 | Slightly different on every call | ~0.028 |
| `KokoroSynthesizer` | [Kokoro 82M v1.0](https://huggingface.co/inference4j/kokoro-82m-v1.0), 8-bit weights | 92 MB | 28 | Deterministic | ~0.075 |

\*Synthesis time divided by the length of the audio, measured with inference4j on an Apple Silicon (M-series)
laptop CPU with ONNX Runtime 1.32 and four intra-op threads. Lower is faster: 0.028 is about 35 times faster than
real time, 0.075 about 13 times.

- **Kitten TTS 2 nano** is small and fast. Its decoder adds random noise, so the same text gives slightly different
  audio on every call.
- **Kokoro 82M** is larger and slower, has more voices, and returns the same audio for the same input.

Both implement `SpeechSynthesizer`, so switching models changes one line.

## Full example

```java
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SpeechOptions;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.Voice;
import io.github.inference4j.preprocessing.audio.AudioData;
import io.github.inference4j.preprocessing.audio.AudioWriter;
import java.nio.file.Path;

public class TextToSpeech {
    public static void main(String[] args) throws Exception {
        try (SpeechSynthesizer tts = KokoroSynthesizer.builder().voice("af_bella").build()) {
            for (Voice voice : tts.voices()) {
                System.out.println(voice.id() + " - " + voice.name() + " (" + voice.description() + ")");
            }

            AudioData audio = tts.synthesize("Leonardo da Vinci painted the Mona Lisa.");
            AudioWriter.write(audio, Path.of("leonardo.wav"));

            AudioData slow = tts.synthesize("Read this part slowly.",
                    SpeechOptions.builder().voice("am_michael").speed(0.8f).build());
            AudioWriter.write(slow, Path.of("slow.wav"));
        }
    }
}
```

Synthesizers are thread-safe: build one and share it.

## Voices

`voices()` lists the voices a synthesizer accepts, each with an id, a name, a description and a locale. A voice can be
named by id or name, in any case (`"af_bella"` or `"Bella"`). An unknown voice fails at `build()`, or with an
`IllegalArgumentException` when passed in `SpeechOptions`.

### Kitten TTS 2 nano

| Id | Description |
|----|-------------|
| `eleanor` (default) | Somber historian (female) |
| `martha` | Weathered radio journalist (female) |
| `serena` | Gentle yoga instructor (female) |
| `iris` | Hushed museum guide (female) |
| `grace` | Soothing nurse (female) |
| `edith` | Elderly grandmother soft (female) |
| `otis` | Rumbling blues musician (male) |
| `vincent` | Hushed museum guide (male) |
| `max` | Energetic sports announcer (male) |
| `danny` | Cheerful podcast host (male) |

### Kokoro 82M

The prefix gives the accent of the voice and its gender: `af_` American female, `am_` American male, `bf_` British
female, `bm_` British male. The description of each voice holds its gender and the quality grade hexgrad gives it
(A is best).

| Group | Voices |
|-------|--------|
| American female (`Locale.US`) | `af_heart` (default, grade A), `af_bella` (A-), `af_nicole` (B-), `af_aoede`, `af_kore`, `af_sarah`, `af_alloy`, `af_nova`, `af_sky`, `af_jessica`, `af_river` |
| American male (`Locale.US`) | `am_fenrir`, `am_michael`, `am_puck`, `am_echo`, `am_eric`, `am_liam`, `am_onyx`, `am_santa`, `am_adam` |
| British female (`Locale.UK`) | `bf_emma` (B-), `bf_isabella`, `bf_alice`, `bf_lily` |
| British male (`Locale.UK`) | `bm_fable`, `bm_george`, `bm_lewis`, `bm_daniel` |

Voices are listed best grade first within each group. The British voices were trained on British phonemes; with the
default phonemizer they speak American pronunciations (rhotic "r", American vowels).

## Per-call options

The builder sets the default voice and speed; `SpeechOptions` overrides them for one call. Fields left unset take the
synthesizer's defaults.

```java
SpeechOptions options = SpeechOptions.builder()
        .voice("martha")
        .speed(1.2f)          // 1 is normal, above 1 faster, below 1 slower
        .build();

AudioData audio = tts.synthesize("The train leaves at 7:45.", options);
```

`SpeechOptions.defaults()` takes every default.

## Streaming

Long text is cut at sentence ends into chunks, each one model call. `synthesize(text, options, listener)` hands each
chunk to the listener as soon as it is ready, on the calling thread, so playback can start before the whole text is
spoken. Joined with the synthesizer's silence between them, the chunks make up what `synthesize(text, options)`
returns.

```java
tts.synthesize(longText, SpeechOptions.defaults(), chunk -> {
    System.out.printf("chunk %d: %s%n", chunk.index(), chunk.text());
    player.play(chunk.audio());            // your audio output
});
```

Each `SpeechChunk` carries its `index()`, the `text()` it speaks, the `phonemes()` the model was given, and its
`audio()`.

A chunk holds as many sentences as fit in the model's input: 350 phonemes for Kitten, 510 for Kokoro. To get the
first chunk sooner, cap the chunk size with `maxChunkPhonemes`; the text is still cut at sentence ends first, so each
chunk is shorter but there are more model calls and a pause at each boundary:

```java
try (SpeechSynthesizer tts = KittenSynthesizer.builder().maxChunkPhonemes(100).build()) {
    tts.synthesize(longText, SpeechOptions.defaults(), chunk -> player.play(chunk.audio()));
}
```

Kokoro also starts a new chunk at each line break, as Kokoro's reference pipeline does, and joins chunks with no
silence; Kitten joins them with 0.15 s of silence.

## WAV output

`AudioWriter` writes 16-bit PCM WAV:

```java
AudioWriter.write(audio, Path.of("speech.wav"));    // to a file
AudioWriter.write(audio, outputStream);             // to a stream
byte[] wav = AudioWriter.toBytes(audio);            // in memory
```

For example, as an HTTP response in Spring MVC:

```java
@PostMapping(value = "/speak", produces = "audio/wav")
public byte[] speak(@RequestBody String text) {
    return AudioWriter.toBytes(tts.synthesize(text));
}
```

`AudioData.samples()` gives the raw float samples (−1 to 1) and `sampleRate()` the rate, for other formats or
audio APIs.

## Spring Boot

The [Spring Boot starter](../guides/spring-boot.md#text-to-speech) registers a `SpeechSynthesizer` bean:

```yaml
inference4j:
  audio:
    speech-synthesizer:
      enabled: true
      model: kokoro          # or kitten (default)
      voice: af_bella
      speed: 1.0
```

## Phonemizer

The models read phonemes, not letters. Both synthesizers turn text into phonemes with an `EnglishPhonemizer`, a Java
port of [misaki](https://github.com/hexgrad/misaki), the English front end Kokoro and Kitten TTS 2 were trained
with:

1. **Normalization**: numbers, dates, times, money, units and abbreviations become words ("$12.50" as "twelve
   dollars and fifty cents").
2. **Lexicons**: misaki's gold and silver dictionaries, with its rules for inflected forms, acronyms and words such
   as "a", "the" and "to".
3. **Homographs** ("to record" and "a record", "I read" in the present and in the past) are read by part of speech,
   chosen by built-in context rules (`HeuristicPosTagger`).
4. **Fallback** for words the lexicons lack: CMUdict, then a small neural G2P model (a 3 MB character-level BART).

The phonemizer files come from [inference4j/g2p-en-us](https://huggingface.co/inference4j/g2p-en-us) (about 14 MB,
4.5 MB of it the neural fallback).

### When a word sounds wrong

`SpeechChunk.phonemes()` shows what the model was given. `EnglishPhonemizer.phonemizeDetailed(String)` goes further:
for each token, its part-of-speech tag, its phonemes and where they came from (`LEXICON`, `CMUDICT`, `NEURAL` or
`PUNCTUATION`).

```java
try (EnglishPhonemizer phonemizer = EnglishPhonemizer.builder().build()) {
    PhonemizedText detail = phonemizer.phonemizeDetailed("Ask inference4j to read the record.");
    for (PhonemizedToken token : detail.tokens()) {
        System.out.println(token.text() + " " + token.tag() + " " + token.phonemes() + " " + token.source());
    }
}
```

Fix a word with your own pronunciation, in misaki's alphabet, and pass the phonemizer to the synthesizer:

```java
try (EnglishPhonemizer phonemizer = EnglishPhonemizer.builder()
            .lexicon(Map.of("inference4j", "ˌɪnfəɹəns fˈɔɹ ʤˈA"))
            .build();
     SpeechSynthesizer kitten = KittenSynthesizer.builder().phonemizer(phonemizer).build();
     SpeechSynthesizer kokoro = KokoroSynthesizer.builder().phonemizer(phonemizer).build()) {
    // ...
}
```

A phonemizer passed to a builder is not closed with the synthesizer, so one `EnglishPhonemizer` can serve several
synthesizers; close it yourself. See [Phonemizer](../reference/api-overview.md#phonemizer) for all its options.

## Builder options

### KittenSynthesizer

| Method | Type | Description |
|--------|------|-------------|
| `.modelId(String)` | `String` | HuggingFace model ID; defaults to `inference4j/kitten-tts-2-nano-en` |
| `.modelSource(ModelSource)` | `ModelSource` | Model resolution strategy; defaults to `HuggingFaceModelSource` |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | ONNX Runtime session config, also used by the default phonemizer |
| `.voice(String)` | `String` | Default voice, by id or name; defaults to `eleanor` |
| `.speed(float)` | `float` | Default speaking rate; defaults to `1`, above 1 is faster |
| `.phonemizer(Phonemizer)` | `Phonemizer` | Text to phonemes; defaults to an `EnglishPhonemizer` from `inference4j/g2p-en-us`, closed with the synthesizer |
| `.maxChunkPhonemes(int)` | `int` | Most phonemes per model call; defaults to the model's limit, 350 |

### KokoroSynthesizer

| Method | Type | Description |
|--------|------|-------------|
| `.modelId(String)` | `String` | HuggingFace model ID; defaults to `inference4j/kokoro-82m-v1.0` |
| `.modelSource(ModelSource)` | `ModelSource` | Model resolution strategy; defaults to `HuggingFaceModelSource` |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | ONNX Runtime session config, also used by the default phonemizer |
| `.voice(String)` | `String` | Default voice, by id or name; defaults to `af_heart` |
| `.speed(float)` | `float` | Default speaking rate; defaults to `1`, above 1 is faster |
| `.phonemizer(Phonemizer)` | `Phonemizer` | Text to phonemes; defaults to an `EnglishPhonemizer` from `inference4j/g2p-en-us`, closed with the synthesizer |
| `.maxChunkPhonemes(int)` | `int` | Most phonemes per model call; defaults to the model's limit, 510 |

## Result types

| Type | Fields | Description |
|------|--------|-------------|
| `AudioData` | `samples()`, `sampleRate()` | Mono audio, floats from −1 to 1, 24 kHz for both models |
| `SpeechChunk` | `index()`, `text()`, `phonemes()`, `audio()` | One streamed chunk |
| `Voice` | `id()`, `name()`, `description()`, `locale()` | A voice from `voices()` |
| `SpeechOptions` | `voice()`, `speed()` | Per-call options; `null` fields take the synthesizer's defaults |

## Licenses

The model weights and voices of both models, and the phonemizer files, are Apache-2.0. hexgrad describes Kokoro's
training data as permissive or non-copyrighted audio; KittenML does not state the training data of Kitten TTS 2.

The phonemizer's lexicon rules are ported from misaki and its text normalizer and fallback from KittenTTS, both
Apache-2.0; the CMU Pronouncing Dictionary is under a BSD-style license. The credits are in the project's
`NOTICE` file, which also ships in the `inference4j-core` jar.

This page is not legal advice; check the licenses for your use.

## Tips

- Share one synthesizer across threads; building one loads the model and the phonemizer.
- Use Kitten for low latency and small downloads, Kokoro for more voices and repeatable output.
- When streaming, a smaller `maxChunkPhonemes` lowers the time to the first audio; the default gives the fewest
  pauses.
- Text with numbers, dates and money is read as words; turn this off with `EnglishPhonemizer.builder()
  .normalizeText(false)` for text already in spoken form.
