# Quarkus

`quarkus-inference4j` brings inference4j's local ONNX models to Quarkus with lazy CDI beans, optional startup warmup,
automatic native resource cleanup, observability integrations, and GraalVM/Mandrel Native Image support.

!!! warning "Incubating — not yet on Maven Central"

    `quarkus-inference4j` is currently incubating at
    [inference4j/quarkus-inference4j](https://github.com/inference4j/quarkus-inference4j) while awaiting the
    **inference4j 0.16.0** release and acceptance into **Quarkiverse** (where it will publish under
    `io.quarkiverse.inference4j`).

    Until 0.16.0 and Quarkiverse onboarding land:

    - For standalone `inference4j` usage before 0.16.0, use [JitPack](../getting-started/installation.md#pre-release-snapshots-jitpack)
      (`com.github.inference4j.inference4j:inference4j-*:main-SNAPSHOT`).
    - For `quarkus-inference4j`, publish `inference4j` to your local Maven repository (`~/.m2`) and install
      `quarkus-inference4j` locally (do not mix JitPack and `io.github.inference4j` coordinates in the same build):

    ```bash
    git clone https://github.com/inference4j/inference4j.git
    git clone https://github.com/inference4j/quarkus-inference4j.git

    ./inference4j/gradlew -p inference4j publishToMavenLocal -Pversion=0.15.1-SNAPSHOT
    mvn -f quarkus-inference4j/pom.xml install -DskipTests
    ```

    The `io.quarkiverse.inference4j` coordinates below are the target Quarkiverse coordinates (and work today against
    a locally installed build).

## Requirements

| | |
|---|---|
| **Quarkus** | 3.40 LTS (Java 17+) |
| **inference4j** | 0.16.0 (currently pre-release snapshot) |
| **ONNX Runtime** | 1.32.0 (pinned by `quarkus-inference4j-bom`) |

## Modules

| Artifact | Purpose | Native Image |
|---|---|---|
| `quarkus-inference4j-bom` | Manages extension and `io.github.inference4j:*` versions and pins ONNX Runtime `1.32.0` | — |
| `quarkus-inference4j` | Core NLP, Audio, Vision, `ModelCache`, SmallRye Health, Micrometer, `/q/inference4j` dashboard, Dev UI | NLP & Audio out of the box; Vision opt-in via `quarkus-awt` |
| `quarkus-inference4j-langchain4j` | CDI adapters for `quarkus-langchain4j` (guardrail, PII redaction, embeddings, reranking, OCR/audio parsers, chat model) + ORT `>= 1.32.0` build-time guard | Guardrail, PII, embeddings, reranking, audio parser out of the box; OCR opt-in via `quarkus-awt` |
| `quarkus-inference4j-genai` | `TextGenerator`, `VisionLanguageModel`, and `WhisperSpeechModel` backed by `onnxruntime-genai` | JVM-only in v1 (fails fast in native builds) |

## Target Maven coordinates

Once published via Quarkiverse (or installed locally as `1.0.0-SNAPSHOT`):

```xml
<dependencyManagement>
    <dependencies>
        <!-- Import before quarkus-langchain4j-bom if you also use quarkus-langchain4j -->
        <dependency>
            <groupId>io.quarkiverse.inference4j</groupId>
            <artifactId>quarkus-inference4j-bom</artifactId>
            <version>${quarkusInference4jVersion}</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency>
        <groupId>io.quarkiverse.inference4j</groupId>
        <artifactId>quarkus-inference4j</artifactId>
    </dependency>
</dependencies>
```

## Quick start

Every model task is **opt-in** at build time so disabled tasks register no CDI beans and are eliminated from native
images.

Enable a task in `application.properties`:

```properties
quarkus.inference4j.nlp.text-classifier.enabled=true
```

Inject the task interface into a CDI bean or JAX-RS resource:

```java
import io.github.inference4j.nlp.TextClassifier;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.QueryParam;

@Path("/sentiment")
public class SentimentResource {

    @Inject
    TextClassifier classifier;

    @GET
    public Object classify(@QueryParam("text") String text) {
        return classifier.classify(text);
    }
}
```

- **Lazy by default:** Models download and initialize on first use. Set `quarkus.inference4j.warmup=true` (or
  `quarkus.inference4j.<domain>.<task>.warmup=true`) to initialize enabled beans on `StartupEvent`.
- **Automatic cleanup:** Every model-owning task bean is registered with `AutoCloseableDestroyer` so ONNX Runtime sessions,
  pooled buffers, and cache leases are released on shutdown.
- **Overrides:** Every bean is a `@DefaultBean`; define your own `@Produces` method for the same interface to replace it.

## Native Image summary

- **NLP & Audio** compile to native executables out of the box on `quay.io/quarkus/ubi9-quarkus-micro-image:2.0`
  (no `quarkus-awt` or `java.desktop` required).
- **Vision & OCR** require `io.quarkus:quarkus-awt` (checked at build time for native builds), container packages
  `freetype`, `fontconfig`, `expat`, and `libstdc++`, copying Quarkus-generated `target/*.so` into `/work/`, and
  passing `-Djava.library.path=/work`.
- **GenAI** (`quarkus-inference4j-genai`) is JVM-only in v1 and fails fast if enabled in a native build.

## Full documentation

The complete Antora documentation — including generated configuration reference tables for every module,
`quarkus-langchain4j` provider selection, `@InputGuardrails` wiring, and Docker Mandrel native build commands — lives
in the extension repository:

- [quarkus-inference4j Antora docs (source)](https://github.com/inference4j/quarkus-inference4j/tree/main/docs)

Once accepted into Quarkiverse, the rendered site will be published at
`https://docs.quarkiverse.io/quarkus-inference4j/dev/`.
