# API Overview

## Package structure

### inference4j-core

| Package | Contents |
|---------|----------|
| `io.github.inference4j` | Core contracts: `InferenceTask`, `Classifier`, `Detector`, `ZeroShotClassifier`, `ZeroShotInput`, `AbstractInferenceTask`, `Tensor`, `TensorType`, `InferenceSession`, `NativeTensors`, `InferenceContext` |
| `io.github.inference4j.session` | Session config: `SessionConfigurer`, `SessionOptions` |
| `io.github.inference4j.model` | Model resolution: `ModelSource`, `HuggingFaceModelSource`, `LocalModelSource`, `ResolvedModel`, `ModelRevision`; cache management: `ModelCache`, `CachedModel`, `CachedSnapshot`, `CachedFile`, `UpdateCheck`, `EvictionResult`, `PruneMode` |
| `io.github.inference4j.dashboard` | Framework-independent dashboard support: `ModelCacheService`, `CacheSummary`, `DiskUsage`, `ModelView`, `ModelCheck`, `UpdateStatus`, `CacheError`; the dashboard's static page under `io/github/inference4j/dashboard/static/` |
| `io.github.inference4j.processing` | Pre/post-processing: `Preprocessor`, `Postprocessor`, `OutputOperator`, `MathOps`, `TruncationPolicy`, `TruncationGuard`, `TokenWindows`, `WindowAggregation`, `TokenLimits` |
| `io.github.inference4j.exception` | Custom exceptions: `ModelLoadException`, `InferenceException`, `InputTooLongException` |
| `io.github.inference4j.tokenizer` | `Tokenizer`, `EncodedInput`, `WordPieceTokenizer`, `BpeTokenizer`, `DecodingBpeTokenizer`, `SentencePieceBpeTokenizer`, `UnigramTokenizer`, `PrecompiledNormalizer`, `SpecialTokens`, `TokenDecoder`, `TokenStream` |
| `io.github.inference4j.preprocessing.text` | `ModelConfig` (HuggingFace config.json parser) |
| `io.github.inference4j.preprocessing.image` | Image transforms pipeline: `ImageTransformPipeline`, `ResizeTransform`, `CenterCropTransform`, `ImageLayout`, `ImagePixels`, `Labels` |
| `io.github.inference4j.preprocessing.audio` | `AudioTransformPipeline`, `AudioTransform`, `AudioData`, `AudioLoader`, `AudioWriter`, `AudioProcessor` |
| `io.github.inference4j.vision` | `ResNetClassifier`, `EfficientNetClassifier`, `YoloV8Detector`, `Yolo26Detector`, `DetrDetector`, `YoloXDetector`, `PicoDetDetector`, `DetectionOps`, `PoseDetector`, `RtmoPoseDetector`, `Pose`, `Keypoint`, `Joint`, `CocoJoint`, `CraftTextDetector`, `PaddleTextDetector`, `PaddleTextRecognizer`, `TrOcrRecognizer`, `TextRecognizer`, `OcrPipeline`, `DbPostProcessor`, `QuadCrop`, `TextLine`, `RecognizedText`, `Point`, `DepthAnythingEstimator`, `Sam2Segmenter`, `Prompt`, `ImageFeatures`, `ImageEmbedder`, `ImageAnnotator`, `TensorImages`, `Colormap` |
| `io.github.inference4j.audio` | `MoonshineRecognizer`, `TranscriptionStream`, `TranscriptListener`, `TranscriptLine`, `Wav2Vec2Recognizer`, `PunctuatedSpeechRecognizer`, `SegmentedSpeechRecognizer`, `SileroVadDetector`, `SpeechSynthesizer`, `KittenSynthesizer`, `KokoroSynthesizer`, `SpeechOptions`, `SpeechChunk`, `Voice` |
| `io.github.inference4j.nlp` | `DistilBertTextClassifier`, `DebertaZeroShotClassifier`, `ZeroShotTextClassifier`, `DecisionModel`, `GliclassDecisionModel`, `DecisionRequest`, `Decisions`, `DecisionQuestion`, `ChoiceQuestion`, `YesNoQuestion`, `ScaleQuestion`, `DecisionAnswer`, `ChoiceAnswer`, `YesNoAnswer`, `ScaleAnswer`, `DebertaPromptInjectionDetector`, `PromptInjectionDetector`, `InjectionCheck`, `SentenceTransformerEmbedder`, `MiniLMSearchReranker`, `BgeSearchReranker`, `BertNerRecognizer`, `GlinerEntityRecognizer`, `OnnxTextGenerator`, `FlanT5TextGenerator`, `BartSummarizer`, `MarianTranslator`, `CoeditGrammarCorrector`, `ChunkedTranslator`, `ChunkedGrammarCorrector`, `MapReduceSummarizer`, `ChunkedSummarizer`, `T5SqlGenerator`, `PunctCapSegModel`, `NamedEntityRecognizer`, `ZeroShotEntityRecognizer`, `NamedEntity`, `TextGenerator`, `Summarizer`, `Translator`, `GrammarCorrector`, `SqlGenerator`, `Language`, `PoolingStrategy`, `QueryDocumentPair` |
| `io.github.inference4j.multimodal` | `ClipClassifier`, `ClipImageEncoder`, `ClipTextEncoder` |
| `io.github.inference4j.phonemizer` | `Phonemizer`, `EnglishPhonemizer`, `PosTagger`, `HeuristicPosTagger`, `PhonemizedText`, `PhonemizedToken`, `PhonemeSource` |
| `io.github.inference4j.generation` | `GenerativeTask`, `GenerationEngine`, `GenerationResult`, `GenerativeSession`, `EncoderDecoderSession`, `ChatTemplate`, `ChatMessage`, `GenerativeModel`, `TokenStreamer` |
| `io.github.inference4j.sampling` | `LogitsProcessor`, `LogitsSampler`, `CategoricalSampler`, `GreedySampler` |

### inference4j-genai

| Package | Contents |
|---------|----------|
| `io.github.inference4j.genai` | `AbstractGenerativeTask`, `ModelSources` |
| `io.github.inference4j.genai.nlp` | `TextGenerator` (onnxruntime-genai backed) |
| `io.github.inference4j.genai.audio` | `WhisperSpeechModel`, `WhisperTask` |
| `io.github.inference4j.genai.vision` | `VisionLanguageModel`, `VisionInput` |

### inference4j-runtime

| Package | Contents |
|---------|----------|
| `io.github.inference4j.routing` | `ModelRouter`, `Route`, `RoutingStrategy`, `WeightedRoutingStrategy`, `RouterMetrics` |

### inference4j-langchain4j

| Package | Contents |
|---------|----------|
| `io.github.inference4j.langchain4j` | LangChain4j adapters: `Inference4jEmbeddingModel`, `Inference4jScoringModel`, `Inference4jDecisionModel`, `Inference4jPiiRedactor`, `Inference4jPromptInjectionGuardrail`, `Inference4jOcrDocumentParser`, `Inference4jAudioDocumentParser`, `Inference4jChatModel`, `Inference4jStreamingChatModel` |

Each adapter implements a LangChain4j interface over an inference4j model:

| Adapter | LangChain4j interface | Wraps |
|---------|----------------------|-------|
| `Inference4jEmbeddingModel` | `EmbeddingModel` (extends `DimensionAwareEmbeddingModel`) | `SentenceTransformerEmbedder` |
| `Inference4jScoringModel` | `ScoringModel` | `SearchReranker` |
| `Inference4jDecisionModel` | `dev.langchain4j.model.decision.DecisionModel` | `io.github.inference4j.nlp.DecisionModel` |
| `Inference4jPiiRedactor` | `DocumentTransformer`; `asTextSegmentTransformer()` gives a `TextSegmentTransformer` | `NamedEntityRecognizer` |
| `Inference4jPromptInjectionGuardrail` | `InputGuardrail` | `PromptInjectionDetector` |
| `Inference4jOcrDocumentParser` | `DocumentParser` | `OcrPipeline` |
| `Inference4jAudioDocumentParser` | `DocumentParser`, plus `parseSegments(InputStream)` | `SpeechRecognizer` |

All adapters are `AutoCloseable` and own the model they wrap (`close()` closes it). LangChain4j is
a `compileOnly` dependency of the module. See the [LangChain4j guide](../guides/langchain4j/index.md).

### inference4j-spring-boot-starter

| Package | Contents |
|---------|----------|
| `io.github.inference4j.autoconfigure` | Auto-configuration, health indicators, the `models` actuator endpoint, the dashboard routes, `Inference4jProperties` |

## Interface hierarchy

```
InferenceTask<I, O>                     // run(I) → O, extends AutoCloseable
├── Classifier<I, C>                    // classify(I) → List<C>
│   ├── ImageClassifier                 // classify(BufferedImage/Path) → List<Classification>
│   └── TextClassifier                  // classify(String) → List<TextClassification>
│                                       //   DistilBertTextClassifier, DebertaPromptInjectionDetector
├── ZeroShotClassifier<I, C>            // classify(I, List<String>) → List<C>, run(ZeroShotInput<I>) → List<C>
│   └── ZeroShotTextClassifier          // classify(String, List<String>) → List<TextClassification>
│                                       //   DebertaZeroShotClassifier (NLI); ClipClassifier is the image counterpart
├── DecisionModel                       // decide(DecisionRequest) → Decisions
│                                       //   GliclassDecisionModel (Apache-2.0, dynamic int8, 2,048 tokens)
├── Detector<I, D>                      // detect(I) → List<D>
│   ├── ObjectDetector                  // detect(BufferedImage/Path[, confidence[, iou]]) → List<Detection>
│   │                                   //   YoloV8Detector, Yolo26Detector (AGPL-3.0); DetrDetector, YoloXDetector, PicoDetDetector (Apache-2.0)
│   ├── PoseDetector                    // detect(BufferedImage/Path[, confidence]) → List<Pose>
│   │                                   //   RtmoPoseDetector (Apache-2.0, COCO-only weights)
│   ├── TextDetector                    // detect(BufferedImage/Path) → List<TextRegion>
│   │                                   //   CraftTextDetector (words), PaddleTextDetector (lines)
│   └── VoiceActivityDetector           // detect(Path/float[]) → List<VoiceSegment>
├── NamedEntityRecognizer               // recognize(String) → List<NamedEntity>
│                                       //   BertNerRecognizer; GlinerEntityRecognizer (default labels)
├── TextRecognizer                      // recognize(BufferedImage) → RecognizedText  (one line image)
│                                       //   PaddleTextRecognizer (printed), TrOcrRecognizer (handwriting)
├── OcrPipeline                         // read(BufferedImage/Path) → List<TextLine>  (class: detect + crop + recognize)
├── DepthEstimator                      // estimate(BufferedImage/Path) → DepthMap
├── PromptableSegmenter                 // encode(BufferedImage/Path) → ImageFeatures
│                                       //   segment(ImageFeatures, Prompt) → SegmentationMask; Sam2Segmenter
├── TextEmbedder                        // encode(String) → float[]
│                                       //   SentenceTransformerEmbedder.encode(String, prefix) per-call prefix
├── ImageEmbedder                       // encode(BufferedImage/Path) → float[]
├── SearchReranker                      // score(String, String) → float
│                                       //   MiniLMSearchReranker, BgeSearchReranker
├── SpeechRecognizer                    // transcribe(Path) → Transcription
│                                       //   MoonshineRecognizer, Wav2Vec2Recognizer,
│                                       //   WhisperSpeechModel (inference4j-genai)
│                                       //   MoonshineRecognizer.stream(vad) → TranscriptionStream (live)
│                                       //   PunctuatedSpeechRecognizer decorates any recognizer
│                                       //   SegmentedSpeechRecognizer cuts long audio at pauses
├── SpeechSynthesizer                   // synthesize(String[, SpeechOptions]) → AudioData
│                                       //   KittenSynthesizer, KokoroSynthesizer;
│                                       //   synthesize(String, SpeechOptions, Consumer<SpeechChunk>)
│                                       //   streams chunk by chunk
├── PunctCapSegModel                    // infer(String) → List<String>  (class)
├── TextGenerator                       // generate(String) → GenerationResult
├── Summarizer                          // summarize(String) → String
│                                       //   MapReduceSummarizer summarizes long text by chunk, then the summaries
│                                       //   ChunkedSummarizer summarizes long text chunk by chunk
├── Translator                          // translate(String) → String
│                                       //   ChunkedTranslator translates long text in chunks
├── GrammarCorrector                    // correct(String) → String
│                                       //   ChunkedGrammarCorrector corrects long text sentence by sentence
└── SqlGenerator                        // generateSql(String, String) → String

PromptInjectionDetector                 // check(String) → InjectionCheck, extends AutoCloseable
ZeroShotEntityRecognizer                // recognize(String, List<String>) → List<NamedEntity>, extends AutoCloseable
                                        //   GlinerEntityRecognizer
```

## AbstractInferenceTask

Most task wrappers extend `AbstractInferenceTask<I, O>`, which enforces a `final run()` method with three stages:

1. **Preprocess**: `I → Map<String, Tensor>` (via `Preprocessor`)
2. **Infer**: `Map<String, Tensor> → Map<String, Tensor>` (via `InferenceSession`)
3. **Postprocess**: `InferenceContext<I> → O` (via `Postprocessor`)

`InferenceContext<I>` carries data across stages — the original input, preprocessed tensors, and output tensors.

Exceptions: `SileroVadDetector` (stateful hidden state), `MoonshineRecognizer` (six graphs),
`MiniLMSearchReranker`, `BgeSearchReranker`, `GliclassDecisionModel`, `ClipClassifier`, and `ClipTextEncoder` do not extend `AbstractInferenceTask`.
`KittenSynthesizer` and `KokoroSynthesizer` run the model once per chunk of text: each chunk is one `AbstractInferenceTask` pass, and the
synthesizer loops over the chunks.

### Generative AI hierarchy

```
GenerativeTask<I, O>                    // generate(I) → O, extends AutoCloseable
└── AbstractGenerativeTask<I, O>        // owns the autoregressive loop
    ├── TextGenerator                   // generate(String), chat(List<ChatMessage>) → GenerationResult
    ├── WhisperSpeechModel              // SpeechRecognizer: transcribe(Path) → Transcription
    └── VisionLanguageModel             // generate(VisionInput) → GenerationResult
```

`GenerativeTask` is the generative counterpart to `InferenceTask`. While `InferenceTask`
performs a single forward pass, `GenerativeTask` runs an iterative generate loop
backed by onnxruntime-genai. `AbstractGenerativeTask` owns the generate loop and
provides hooks for subclasses: `prepareGenerator()`, `createStream()`, `parseOutput()`,
and `createParams()` (for model-specific generation options like temperature and max length).
See [Generative AI](../generative-ai/introduction.md) for details.

## Phonemizer

`Phonemizer` turns text into phonemes, the input of speech synthesis models. `EnglishPhonemizer` writes US English in
misaki's phoneme alphabet, which Kokoro and Kitten TTS 2 were trained on, without espeak-ng:

```java
try (EnglishPhonemizer phonemizer = EnglishPhonemizer.builder().build()) {
    phonemizer.phonemize("The meeting is at 3:45pm.");
    // ðə mˈiTɪŋ ɪz æt θɹˈi fˌɔɹTifˈIv pˌiˈɛm.
}
```

1. **Text normalization**: numbers, dates, times, money, units and abbreviations become words ("$12.50" as "twelve
   dollars and fifty cents").
2. **Lexicon rules**, ported from [misaki](https://github.com/hexgrad/misaki): the gold, then silver lexicon;
   homograph readings by part of speech; special cases such as "a", "the", "to" and "used to"; the `-s`, `-ed` and
   `-ing` rules for inflected forms; acronyms read letter by letter.
3. **Fallback** for words the lexicons lack: CMUdict, then a small neural G2P model (a 3 MB character-level BART).

Files come from [inference4j/g2p-en-us](https://huggingface.co/inference4j/g2p-en-us).

| Builder option | Default | Description |
|----------------|---------|-------------|
| `lexicon(Map<String, String>)` | none | Pronunciations that take precedence over the lexicons |
| `posTagger(PosTagger)` | `HeuristicPosTagger` (context rules) | Chooses homograph readings ("to record", "a record"); `PosTagger.none()` keeps the default reading. Build `new HeuristicPosTagger(phonemizer.homographs())` to combine the rules with your own tagger |
| `neuralFallback(boolean)` | `true` | `false` skips the ONNX files; words outside the lexicons and CMUdict are left out |
| `normalizeText(boolean)` | `true` | `false` for text already in spoken form |

`phonemizeDetailed(String)` returns a `PhonemizedText` with the normalized text and, for each token, its tag,
phonemes and `PhonemeSource` (`LEXICON`, `CMUDICT`, `NEURAL` or `PUNCTUATION`). `unspoken()` lists the tokens
nothing could say.

On the 720 Harvard sentences, the output matches the reference front end (Kitten TTS 2 with misaki and spaCy) on
718 sentences; the two differences are homographs.

`normalize(String)` returns the text in the spoken form the phonemizer reads. Speech synthesizers split this
normalized text into sentences, so that the period of an abbreviation such as "Dr." does not end a sentence.

## Speech synthesis

`SpeechSynthesizer` turns text into speech, returned as mono `AudioData` (24 kHz for `KittenSynthesizer` and
`KokoroSynthesizer`). English
text is phonemized with an `EnglishPhonemizer`.

```java
try (SpeechSynthesizer tts = KittenSynthesizer.builder().build()) {
    AudioData audio = tts.synthesize("Marie Curie won two Nobel prizes, in 1903 and 1911.");
    AudioWriter.write(audio, Path.of("curie.wav"));

    AudioData fast = tts.synthesize("Good morning.", SpeechOptions.builder().voice("martha").speed(1.2f).build());
    byte[] wav = AudioWriter.toBytes(fast);   // e.g. an audio/wav HTTP response
}
```

Long text is cut into chunks at sentence ends, each chunk being one model call. `synthesize(String, SpeechOptions,
Consumer<SpeechChunk>)` hands each chunk to the listener as soon as it is ready, so playback can start before the
whole text is spoken; joined with the synthesizer's silence between chunks, the streamed chunks make up what
`synthesize(String, SpeechOptions)` returns. Each `SpeechChunk` carries the phonemes the model was given, which
shows why a word sounds wrong. `voices()` lists the voices a `SpeechOptions` can name.

| `KittenSynthesizer` builder option | Default | Description |
|------------------------------------|---------|-------------|
| `voice(String)` | the model's default (`eleanor` for nano) | Default voice, by id or name |
| `speed(float)` | `1` | Default speaking rate; above 1 is faster |
| `phonemizer(Phonemizer)` | `EnglishPhonemizer` from `inference4j/g2p-en-us` | Text to phonemes. A phonemizer given here is not closed with the synthesizer, so one can serve several synthesizers |
| `maxChunkPhonemes(int)` | model's limit (350) | Caps the phonemes per model call so streaming delivers the first chunk sooner, at the cost of more calls; text is still cut at sentence ends first |

Presets: `KittenSynthesizer.nano()` (default), [inference4j/kitten-tts-2-nano-en](https://huggingface.co/inference4j/kitten-tts-2-nano-en),
17 MB, 10 English voices, Apache-2.0. The model adds random noise in its decoder, so the same text gives slightly
different audio on every call.

```java
try (SpeechSynthesizer tts = KokoroSynthesizer.builder().voice("am_michael").build()) {
    AudioWriter.write(tts.synthesize("Leonardo da Vinci painted the Mona Lisa."), Path.of("leonardo.wav"));
}
```

| `KokoroSynthesizer` builder option | Default | Description |
|------------------------------------|---------|-------------|
| `voice(String)` | `af_heart` | Default voice, by id (`am_michael`) or name (`Michael`) |
| `speed(float)` | `1` | Default speaking rate; above 1 is faster |
| `phonemizer(Phonemizer)` | `EnglishPhonemizer` from `inference4j/g2p-en-us` | Text to phonemes. A phonemizer given here is not closed with the synthesizer, so one can serve several synthesizers |
| `maxChunkPhonemes(int)` | model's limit (510) | Caps the phonemes per model call so streaming delivers the first chunk sooner, at the cost of more calls; text is still cut at sentence ends first |

Model: [inference4j/kokoro-82m-v1.0](https://huggingface.co/inference4j/kokoro-82m-v1.0), Kokoro 82M v1.0 with 8-bit
weights, 92 MB, Apache-2.0. 28 voices: 20 American (`af_*`, `am_*`, `Locale.US`) and 8 British (`bf_*`, `bm_*`,
`Locale.UK`). The British voices were trained on British phonemes; with the default `EnglishPhonemizer` they speak
American pronunciations in a British voice. Line breaks start a new chunk, as in Kokoro's reference pipeline, and
chunks are joined with no silence. The output is deterministic and about 3 dB louder than PyTorch Kokoro's.

See [Text-to-Speech](../use-cases/text-to-speech.md) for voices, streaming and measured speed.

## Result types

| Type | Fields | Used by |
|------|--------|---------|
| `Classification` | `label()`, `index()`, `confidence()` | `ResNetClassifier`, `EfficientNetClassifier`, `ClipClassifier` |
| `TextClassification` | `label()`, `index()`, `confidence()` | `DistilBertTextClassifier`, `DebertaPromptInjectionDetector`, `DebertaZeroShotClassifier` |
| `InjectionCheck` | `probability()`, `threshold()`, `isInjection()` | `DebertaPromptInjectionDetector` |
| `NamedEntity` | `text()`, `label()`, `start()`, `end()`, `score()` | `BertNerRecognizer`, `GlinerEntityRecognizer` |
| `Detection` | `label()`, `classIndex()`, `confidence()`, `box()` | `YoloV8Detector`, `Yolo26Detector`, `DetrDetector`, `YoloXDetector`, `PicoDetDetector` |
| `Pose` | `person()` (a `Detection` labeled `person`), `keypoints()`, `keypoint(Joint)`, `has(Joint)`, `angle(Joint, Joint, Joint)` | `RtmoPoseDetector` (any `PoseDetector`) |
| `Keypoint` | `joint()`, `x()`, `y()`, `confidence()`, `point()` | Embedded in `Pose` |
| `CocoJoint` | enum of the 17 COCO joints (implements `Joint`: `index()`, `name()`); `edges()` → `List<Joint.Edge>` | `Pose.keypoint(Joint)`, `ImageAnnotator.annotatePoses` |
| `TextRegion` | `box()`, `polygon()`, `confidence()` | `CraftTextDetector`, `PaddleTextDetector` |
| `TextLine` | `text()`, `confidence()`, `region()` | `OcrPipeline` |
| `RecognizedText` | `text()`, `confidence()` | `PaddleTextRecognizer`, `TrOcrRecognizer` (any `TextRecognizer`) |
| `Point` | `x()`, `y()` | Embedded in `TextRegion.polygon()`; `Keypoint.point()` |
| `BoundingBox` | `x1()`, `y1()`, `x2()`, `y2()` | Embedded in `Detection` (and so in `Pose`), `TextRegion` |
| `DepthMap` | `values()`, `width()`, `height()`, `at()`, `min()`, `max()`, `toImage()` | `DepthAnythingEstimator` |
| `SegmentationMask` | `mask()`, `width()`, `height()`, `score()`, `contains()`, `area()`, `boundingBox()`, `applyTo()`, `overlay()`, `toImage()` | `Sam2Segmenter` |
| `Transcription` | `text()`, `segments()` | `MoonshineRecognizer`, `Wav2Vec2Recognizer`, `WhisperSpeechModel` |
| `TranscriptLine` | `id()`, `text()`, `start()`, `end()`, `completed()` | `TranscriptionStream` (via `TranscriptListener`) |
| `VoiceSegment` | `start()`, `end()`, `duration()`, `confidence()` | `SileroVadDetector` |
| `GenerationResult` | `text()`, `promptTokens()`, `generatedTokens()`, `duration()` | `OnnxTextGenerator`, `FlanT5TextGenerator`, `BartSummarizer`, `MarianTranslator`, `CoeditGrammarCorrector`, `ChunkedTranslator`, `ChunkedGrammarCorrector`, `MapReduceSummarizer`, `ChunkedSummarizer`, `TextGenerator`, `VisionLanguageModel` |
| `QueryDocumentPair` | `query()`, `document()` | `MiniLMSearchReranker`, `BgeSearchReranker`, `SearchReranker` |
| `VisionInput` | `imagePath()`, `prompt()` | `VisionLanguageModel` |
| `PhonemizedText` | `text()`, `phonemes()`, `tokens()`, `unspoken()` | `EnglishPhonemizer` |
| `PhonemizedToken` | `text()`, `tag()`, `whitespace()`, `phonemes()`, `source()` | Embedded in `PhonemizedText` |
| `AudioData` | `samples()`, `sampleRate()` | `SpeechSynthesizer` output; `AudioLoader`, `AudioWriter` |
| `SpeechChunk` | `index()`, `text()`, `phonemes()`, `audio()` | `SpeechSynthesizer` streaming |
| `Voice` | `id()`, `name()`, `description()`, `locale()` | `SpeechSynthesizer.voices()` |
| `SpeechOptions` | `voice()`, `speed()` (`null` takes the synthesizer's default); `builder()`, `defaults()` | `SpeechSynthesizer.synthesize` |

## Builder pattern

All task wrappers follow a consistent builder pattern:

```java
try (var task = SomeWrapper.builder()
        .modelId("org/model-name")              // HuggingFace model ID
        .modelSource(new LocalModelSource(...)) // optional: custom model source
        .sessionOptions(opts -> opts.addCoreML()) // optional: ONNX Runtime config
        // ... task-specific options ...
        .build()) {
    task.run(input);
}
```

## Model cache

`HuggingFaceModelSource` caches each repo as snapshots, one per Hub commit. See
[Model loading](../guides/model-loading.md#managing-the-cache).

| Type | Methods / components | Description |
|------|----------------------|-------------|
| `ResolvedModel` | `directory()`, `file(name)`, `revision()`, `retain()`, `close()`, `unmanaged(Path)` | An opened model directory; keeps its snapshot on disk until closed. Returned by `ModelSource.open(...)`. |
| `ModelRevision` | `repoId()`, `commit()` | The repo commit a model was loaded from (`unknown` for files adopted offline from an older cache) |
| `ModelCache` | `list()`, `find()`, `check()`, `update()`, `evict()`, `prune()`, `directory()`, `defaultCache()` | Inspects and manages a cache; from `HuggingFaceModelSource.cache()` |
| `CachedModel` | `repoId()`, `revision()`, `lastChecked()`, `remoteRevision()`, `updateAvailable()`, `snapshots()`, `sizeBytes()`, `stale()` | A cached repo |
| `CachedSnapshot` | `revision()`, `current()`, `leases()`, `files()`, `sizeBytes()` | One snapshot of a repo |
| `CachedFile` | `path()`, `id()`, `sizeBytes()` | A file in a snapshot |
| `UpdateCheck` | `repoId()`, `cachedRevision()`, `remoteRevision()`, `changedFiles()`, `checkedAt()`, `updateAvailable()` | What the Hub reported for a cached repo |
| `EvictionResult` | `removed()`, `inUse()`, `freedBytes()` | What an eviction or prune removed and kept |
| `PruneMode` | `AUTO`, `MANUAL` | Whether superseded snapshots are deleted after each update |

### Model cache service

`ModelCacheService` wraps a `ModelCache` with what a web tier needs, independent of any web framework. The Spring
Boot actuator endpoint and dashboard run on it, and other framework integrations can expose the same operations.
It is thread-safe and owns the thread that runs updates; `close()` stops it.

| Method | Returns | Description |
|--------|---------|-------------|
| `summary()` | `CacheSummary` | Totals over the cached repos (models, snapshots, snapshots in use, updates available, stale, updating, size, superseded size), and the `DiskUsage` of the cache's volume |
| `models()` / `model(repoId)` | `List<ModelView>` / `Optional<ModelView>` | Cached repos from local state; a `ModelView` adds `stale`, `updating` and an optional `ModelCheck` to `CachedModel` |
| `check(repoId)` | `Optional<ModelView>` | Asks the Hub whether the repo changed; a check younger than a minute is reused |
| `startUpdate(repoId)` | `Optional<UpdateStatus>` | Starts an update in the background, one at a time: `ACCEPTED` or `ALREADY_RUNNING` |
| `evict(repoId[, revision])` | `Optional<EvictionResult>` | Evicts the repo, or one snapshot; empty when not cached |
| `prune()` | `EvictionResult` | Deletes superseded snapshots not in use |
| `error(RuntimeException)` | `CacheError` | The HTTP status (400, 409, 502, 503) and message for a failure, without the cache directory |

`InferenceSession.create(ResolvedModel, String fileName[, SessionConfigurer | SessionOptions])` creates a session that
retains the model until it is closed, and `InferenceSession.modelRevision()` returns the revision it was loaded from.
The genai tasks expose the same through `AbstractGenerativeTask.modelRevision()`.

## Thread safety

Models are expensive to build and cheap to call, so build each one once and share it, for example as a Spring singleton
bean. The split mirrors Hibernate's `SessionFactory` and `Session`:

!!! note "Models are thread-safe; per-stream helpers are not"
    - **Model wrappers and `InferenceSession` are thread-safe.** One instance can serve many threads.
    - **Most wrappers run calls in parallel.** ONNX Runtime runs concurrent inferences on one session.
    - **Generators run calls one at a time.** That covers `OnnxTextGenerator`, `FlanT5TextGenerator`, `BartSummarizer`,
      `MarianTranslator`, `CoeditGrammarCorrector`, `T5SqlGenerator` and the `inference4j-genai` tasks. Each keeps a
      KV cache for the length of a generation, which can take hundreds of MB, and frees it when the call ends. A
      thread waiting its turn can be interrupted. Calling `generate` again from a token listener throws
      `IllegalStateException`.
    - **`TrOcrRecognizer` reads one line at a time**, for the same reason: its decoder keeps a KV cache while it
      writes a line. Build one recognizer per thread to read lines in parallel.
    - **`MoonshineRecognizer` runs calls in parallel**, `transcribe` and every `TranscriptionStream` included. Each
      call or open line keeps its own caches, so memory grows with the calls in progress. `TranscriptListener`
      callbacks run on the stream's thread with no lock held, so a slow listener delays only its own stream.
    - **`EnglishPhonemizer` runs calls in parallel.** Only its neural fallback, which fires on rare words, runs one
      word at a time; it remembers the words it has spelled.
    - **`KittenSynthesizer` and `KokoroSynthesizer` run calls in parallel.** A streaming call delivers its chunks on the calling thread with
      no lock held.
    - **Per-stream helpers are not thread-safe.** That covers `TranscriptionStream`, `TokenStream`,
      `NativeTensors`, and the low-level `OnnxGenerativeSession` and `EncoderDecoderSession`. Use each from one
      thread.
    - **Closing is safe.** `close()` waits for calls in progress to finish. Later calls throw `IllegalStateException`.
      Closing a generator from its own token listener throws `IllegalStateException`. A `MoonshineRecognizer` can be
      closed from a transcript listener; its streams then throw on the next `addAudio`.

!!! tip "Parallel generation and CPU threads"
    For parallel generation, build one generator per thread. Each instance loads its own copy of the weights, so
    memory grows with every instance. Concurrent calls also share the CPU: by default each inference uses one thread
    per physical core (ONNX Runtime's default) for one call. When you serve several calls at once, call `opts.setIntraOpNumThreads(n)` in
    `sessionOptions(...)` with a lower `n`, so the calls do not compete for the same cores. The same applies to many
    concurrent `TranscriptionStream`s on one `MoonshineRecognizer`. See
    [Hardware acceleration](../guides/hardware-acceleration.md).

## Functional interfaces

| Interface | Signature | Description |
|-----------|-----------|-------------|
| `SessionConfigurer` | `void configure(SessionOptions) throws OrtException` | ONNX Runtime session customization |
| `ModelSource` | `Path resolve(String modelId)` (with `open(...)` defaults returning a `ResolvedModel`) | Model file resolution |
| `Preprocessor<I, O>` | `O process(I input)` | Input transformation |
| `Postprocessor<I, O>` | `O process(I input)` | Output transformation |
| `OutputOperator` | `float[] apply(float[] values)` | Activation function (softmax, sigmoid, identity) |
| `ChatTemplate` | `String format(String userMessage)`, `String format(List<ChatMessage> messages)` (default: unsupported) | Prompt formatting for generative models |
| `Phonemizer` | `String phonemize(String text)` (with a `normalize(String)` default that returns the text) | Text to phonemes |
| `PosTagger` | `List<String> tag(List<String> tokens)` | Part-of-speech tags for homographs; `PosTagger.none()` tags nothing |
