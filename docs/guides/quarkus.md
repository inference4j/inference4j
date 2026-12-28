# Quarkus

`quarkus-inference4j` brings inference4j's local ONNX models to Quarkus with lazy CDI beans, optional startup warmup,
automatic native resource cleanup, observability integrations, and GraalVM/Mandrel Native Image support.

!!! warning "Incubating — not yet on Maven Central"

    `quarkus-inference4j` is hosted in **Quarkiverse** at
    [quarkiverse/quarkus-inference4j](https://github.com/quarkiverse/quarkus-inference4j) (publishing under
    `io.quarkiverse.inference4j`) and is awaiting its first Quarkiverse release.

    Until the first Quarkiverse release lands, install `quarkus-inference4j` locally from source (it resolves
    `inference4j` `0.16.0` from Maven Central once `quarkus-inference4j` bumps `<inference4j.version>` to `0.16.0`):

    ```bash
    git clone https://github.com/quarkiverse/quarkus-inference4j.git
    mvn -f quarkus-inference4j/pom.xml install -DskipTests -Dinference4j.version=0.16.0
    ```

    If `quarkus-inference4j/pom.xml` still declares `0.15.1-SNAPSHOT`, also override `<inference4j.version>0.16.0</inference4j.version>`
    in your application build (because the installed parent POM is not flattened).

    The `io.quarkiverse.inference4j` coordinates below work today against a locally installed build.

## Requirements

| | |
|---|---|
| **Quarkus** | 3.40 LTS (Java 17+) |
| **inference4j** | 0.16.0 |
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

- [quarkus-inference4j Antora docs (source)](https://github.com/quarkiverse/quarkus-inference4j/tree/main/docs)

The rendered Quarkiverse site publishes at `https://docs.quarkiverse.io/quarkus-inference4j/dev/`.
