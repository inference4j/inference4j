# Micronaut

`inference4j-micronaut` brings inference4j's local ONNX models to Micronaut 4 with opt-in lazy singleton beans,
optional startup warmup, automatic native resource cleanup, Micrometer metrics, health checks, cache management
endpoints, optional LangChain4j adapters, and bundled GraalVM Native Image configuration.

## Requirements

| | |
|---|---|
| **Micronaut** | 4.10.x (Java 17 and Java 21; runs on Java 17–25) |
| **inference4j** | 0.16.0 (pre-release snapshots available via [JitPack](../getting-started/installation.md#pre-release-snapshots-jitpack)) |
| **ONNX Runtime** | 1.32.0 (included transitively via `inference4j-core`) |

!!! note "Micronaut 5"
    Micronaut 5 requires Java 25 and Jackson 3. `inference4j-micronaut` targets Micronaut 4.10.x so it stays aligned
    with inference4j's Java 17 baseline.

## Add the dependency

=== "Gradle"

    ```groovy
    implementation 'io.github.inference4j:inference4j-micronaut:${inference4jVersion}'
    ```

=== "Maven"

    ```xml
    <dependency>
        <groupId>io.github.inference4j</groupId>
        <artifactId>inference4j-micronaut</artifactId>
        <version>${inference4jVersion}</version>
    </dependency>
    ```

Until **0.16.0** lands on Maven Central, use the JitPack snapshot coordinate
`com.github.inference4j.inference4j:inference4j-micronaut:main-SNAPSHOT` (see
[Installation &rarr; JitPack](../getting-started/installation.md#pre-release-snapshots-jitpack)).

All integrations beyond `inference4j-core` and `inference4j-runtime` are optional (`compileOnly`) and activate only
when your application declares them:

- `inference4j-genai` — LLM, vision-language, and Whisper tasks
- `inference4j-langchain4j` + `dev.langchain4j:langchain4j-core` (`>= 1.21.0`) — LangChain4j adapters
- `io.micrometer:micrometer-core` — `MicrometerRouterMetrics`
- `io.micronaut:micronaut-management` — `HealthIndicator` and `@Endpoint(id = "models")`
- `io.micronaut:micronaut-http-server` + `io.micronaut.serde:micronaut-serde-jackson` (or another Micronaut Serde implementation) — `/inference4j` dashboard

## Quick start

Every model task is **opt-in**: nothing downloads or initializes until you enable it in `application.yml`.

```yaml
inference4j:
  nlp:
    text-classifier:
      enabled: true
```

Inject the task interface into a controller or service:

```java
import io.github.inference4j.nlp.TextClassification;
import io.github.inference4j.nlp.TextClassifier;
import io.micronaut.http.annotation.Controller;
import io.micronaut.http.annotation.Get;
import io.micronaut.http.annotation.QueryValue;
import java.util.List;

@Controller("/sentiment")
public class SentimentController {

    private final TextClassifier classifier;

    public SentimentController(TextClassifier classifier) {
        this.classifier = classifier;
    }

    @Get
    public List<TextClassification> classify(@QueryValue String text) {
        return classifier.classify(text);
    }
}
```

- **Lazy by default:** Micronaut `@Singleton` beans are created on first injection. If you inject a task into an eager
  `@Context` bean, inject `BeanProvider<TextClassifier>` to keep model loading lazy.
- **Startup warmup:** Set `inference4j.warmup: true` (or `inference4j.<domain>.<task>.warmup: true`) to initialize
  selected enabled beans on `StartupEvent`. Set a task's `warmup: false` to opt it out of global warmup.
- **Automatic cleanup:** Model-owning beans declare `@Bean(preDestroy = "close")` so ONNX Runtime sessions and cache
  leases close cleanly on shutdown.
- **Overrides:** Define your own bean for any task interface (`TextClassifier`, `ModelSource`, `RouterMetrics`, etc.)
  to replace the auto-configured bean.

## Configuration overview

### Cache, warmup & native library path

| Property | Default | Description |
|---|---|---|
| `inference4j.cache-dir` | unset | Overrides `HuggingFaceModelSource` cache directory |
| `inference4j.offline` | unset | Disables remote Hugging Face Hub calls when `true` |
| `inference4j.native-library-path` | unset | Sets `onnxruntime.native.path` eagerly at startup (if unset) for read-only or `noexec` `/tmp` |
| `inference4j.warmup` | `false` | Eagerly initializes enabled task beans on `StartupEvent` |

### NLP, Vision, Audio & GenAI tasks

| Domain | Property prefix | Notable options |
|---|---|---|
| **NLP** | `inference4j.nlp.text-classifier.*` | `enabled`, `model-id`, `warmup` |
| **NLP** | `inference4j.nlp.text-embedder.*` | `enabled`, `model-id` (required), `warmup` |
| **NLP** | `inference4j.nlp.search-reranker.*` | `enabled`, `model` (`minilm` / `bge`), `model-id`, `warmup` |
| **NLP** | `inference4j.nlp.named-entity-recognizer.*` | `enabled`, `model-id`, `warmup` |
| **NLP** | `inference4j.nlp.prompt-injection-detector.*` | `enabled`, `model-id`, `injection-label`, `threshold`, `max-length`, `stride`, `warmup` |
| **NLP** | `inference4j.nlp.zero-shot-entity-recognizer.*` | `enabled`, `preset` (`pii` / `small`), `model-id`, `labels`, `threshold`, `multi-label`, `stride`, `warmup` |
| **NLP** | `inference4j.nlp.decision-model.*` | `enabled`, `model-id`, `max-length`, `yes-no-threshold`, `warmup` |
| **Vision** | `inference4j.vision.image-classifier.*` | `enabled`, `model-id`, `warmup` |
| **Vision** | `inference4j.vision.object-detector.*` | `enabled`, `architecture` (`detr` / `yolov8` / `yolo26`), `model-id`, `warmup` |
| **Vision** | `inference4j.vision.pose-detector.*` | `enabled`, `model-id`, `confidence-threshold`, `warmup` |
| **Vision** | `inference4j.vision.text-detector.*` | `enabled`, `model-id`, `warmup` |
| **Audio** | `inference4j.audio.speech-recognizer.*` | `enabled`, `model-id`, `warmup` |
| **Audio** | `inference4j.audio.vad.*` | `enabled`, `model-id`, `warmup` |
| **Audio** | `inference4j.audio.speech-synthesizer.*` | `enabled`, `model` (`kitten` / `kokoro`), `model-id`, `voice`, `speed`, `max-chunk-phonemes`, `warmup` |
| **GenAI** | `inference4j.genai.text-generator.*` | `enabled`, `model`, `max-length`, `max-new-tokens`, `temperature`, `top-k`, `top-p`, `repetition-penalty`, `intra-op-threads`, `warmup` |
| **GenAI** | `inference4j.genai.vision-language.*` | `enabled`, `model`, `max-length`, `temperature`, `top-k`, `top-p`, `intra-op-threads`, `warmup` |
| **GenAI** | `inference4j.genai.whisper.*` | `enabled`, `model-id`, `language`, `task` (`transcribe` / `translate`), `max-length`, `temperature`, `top-k`, `top-p`, `intra-op-threads`, `warmup` |

!!! note "Whisper & GenAI presets"
    - Enabling `inference4j.genai.whisper.enabled: true` with `inference4j-genai` on the classpath automatically backs
      off `Wav2Vec2Recognizer` so `WhisperSpeechModel` becomes the sole `SpeechRecognizer` bean (and skips warming it
      via `speech-recognizer` when `whisper.warmup: false`).
    - `TextGenerator` and `VisionLanguageModel` presets resolve weights through
      `HuggingFaceModelSource.defaultInstance()`. To use a custom `ModelSource`, define your own bean.

### Observability & model cache management

| Property | Default | Description |
|---|---|---|
| `inference4j.metrics.enabled` | `true` | Wires `MicrometerRouterMetrics` when a `MeterRegistry` bean exists (otherwise `NoOpRouterMetrics`) |
| `inference4j.health.enabled` | `true` | Registers `Inference4jHealthIndicator` (zero-instantiation `tasks` / `loadedTasks` + TTL-cached `staleModels` & `updatesAvailable`) |
| `inference4j.health.model-cache-ttl` | `10s` | How long the local `ModelCache.list()` snapshot is reused by health checks |
| `inference4j.endpoints.models.enabled` | `true` | Exposes Micronaut Management `@Endpoint(id = "models")` (`GET /models`, `GET /models?repo=org/name[&check=true]`, `POST /models`, `DELETE /models[?repo=&revision=]`) |
| `inference4j.endpoints.models.read-only` | `true` | Rejects `POST` and `DELETE` on `/models` with HTTP `403` |
| `inference4j.dashboard.enabled` | `false` | Serves the standalone web UI and JSON API from `inference4j-core` |
| `inference4j.dashboard.path` | `/inference4j` | Base path for the dashboard (JSON API under `<path>/api`) |
| `inference4j.dashboard.read-only` | `true` | Rejects mutating dashboard API requests with HTTP `403` |

## LangChain4j adapters

Add `io.github.inference4j:inference4j-langchain4j` and `dev.langchain4j:langchain4j-core` (`>= 1.21.0`) to enable
optional adapters under `inference4j.langchain4j.*`:

- `embedding-model` (`EmbeddingModel`, falls back to `inference4j.nlp.text-embedder.model-id`)
- `scoring-model` (`Inference4jScoringModel`, wraps `SearchReranker`)
- `prompt-injection-guardrail` (`Inference4jPromptInjectionGuardrail`, wraps `PromptInjectionDetector`)
- `pii-redactor` (`Inference4jPiiRedactor` + `TextSegmentTransformer`, `source: zero-shot` or `named-entity-recognizer`)
- `audio-document-parser` (`@Named("inference4j-audio")`, wraps `SpeechRecognizer`)
- `ocr-document-parser` (`@Named("inference4j-ocr")`, isolated factory owning `OcrPipeline`)
- `chat-model` (`ChatModel` + `StreamingChatModel`, isolated factory wrapping `TextGenerator`)

!!! warning "Micronaut 4 `micronaut-langchain4j` version gap"
    The Micronaut `4.10.x` BOM manages `micronaut-langchain4j:1.3.x`, which pins `dev.langchain4j:1.5.0`.
    `inference4j-langchain4j` requires **`langchain4j-core >= 1.21.0`** (and `onnxruntime >= 1.32.0`).
    `inference4j-micronaut` verifies both at runtime and fails fast with an actionable message; declare
    `dev.langchain4j:langchain4j-core:1.23.0` (or newer) directly in your build on Micronaut 4.

## GraalVM Native Image

`inference4j-micronaut` bundles `META-INF/native-image/io.github.inference4j/inference4j-micronaut/native-image.properties`
and `Inference4jNativeFeature`, which automatically configures:

- **Runtime initialization:** `ai.onnxruntime`, `io.github.inference4j.vision`,
  `io.github.inference4j.preprocessing.image`, and `io.github.inference4j.model.HuggingFaceModelSource`.
- **JNI metadata:** All 18 ONNX Runtime 1.32.0 JNI callback classes (only when `OnnxRuntime` is reachable).
- **Single-platform native libraries:** Registers only the target OS/arch shared libraries via
  `Platform.includedIn(...)` (override with `-Dinference4j.native.platform=linux-aarch64`), avoiding multi-platform
  and `.dSYM` bloat.
- **Resources & HTTPS:** Enables `--enable-url-protocols=https`, registers `imagenet-labels.txt` / `coco-labels.txt`
  when `Labels` is reachable, and registers dashboard static assets when `Inference4jDashboardController` is reachable.
- **Tiered support:**
  - **Tier 1 (NLP & Audio):** Enable **Micronaut AOT** (`deduceEnvironment = true`) so disabled Vision bean definitions
    are stripped before `native-image` runs, keeping binaries free of `java.desktop`/AWT.
  - **Tier 2 (Vision & OCR):** Requires Linux runtime packages `freetype`, `fontconfig`, `expat`, and `libstdc++` in
    your container image.
  - **Tier 3 (GenAI):** JVM-only in v1; `Inference4jNativeFeature` fails fast if `TextGenerator`,
    `VisionLanguageModel`, or `WhisperSpeechModel` becomes reachable (override with
    `-Dinference4j.native.allow-genai=true`).

!!! tip "ARM64 & macOS reachability metadata"
    Oracle's `graalvm-reachability-metadata` repository currently maps `com.microsoft.onnxruntime:onnxruntime` to
    hardcoded `linux-x64` libraries only. On non-`linux-x64` targets, exclude it from the metadata repository so dead
    `linux-x64` `.so` files are not bundled alongside the libraries registered by `Inference4jNativeFeature`:

    ```groovy
    graalvmNative {
        metadataRepository {
            excludedModules.add('com.microsoft.onnxruntime:onnxruntime')
        }
    }
    ```
