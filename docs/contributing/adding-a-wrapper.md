# Adding a Wrapper

This guide explains the internals of inference4j for contributors who want to add support for a new model.

## Architecture overview

Every wrapper follows the same three-stage pattern enforced by `AbstractInferenceTask`:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '18px'}}}%%
flowchart TD
    Input["<b>I — domain input</b><br>String, BufferedImage, Path"]

    subgraph AbstractInferenceTask["AbstractInferenceTask (final run)"]
        Pre["<b>Preprocessor</b><br>domain input → Map of String, Tensor"]
        Session["<b>InferenceSession.run()</b><br>ONNX Runtime forward pass"]
        Post["<b>Postprocessor</b><br>Map of String, Tensor → domain output"]
        Pre --> Session --> Post
    end

    Output["<b>O — domain output</b><br>Classification, Transcription, Detection"]

    Input --> Pre
    Post --> Output
```

The `run()` method is `final` — you can't override it. Instead, you provide a `Preprocessor` and a `Postprocessor` to the constructor, and the base class wires the pipeline together.

## Core types

### AbstractInferenceTask

```java
public abstract class AbstractInferenceTask<I, O> implements InferenceTask<I, O> {

    protected final InferenceSession session;
    protected final Preprocessor<I, Map<String, Tensor>> preprocessor;
    protected final Postprocessor<InferenceContext<I>, O> postprocessor;

    protected AbstractInferenceTask(
            InferenceSession session,
            Preprocessor<I, Map<String, Tensor>> preprocessor,
            Postprocessor<InferenceContext<I>, O> postprocessor) {
        // ...
    }

    @Override
    public final O run(I input) {
        Map<String, Tensor> inputs = preprocessor.process(input);
        Map<String, Tensor> outputs = session.run(inputs);
        return postprocessor.process(new InferenceContext<>(input, inputs, outputs));
    }
}
```

Key points:

- `I` is the domain input type (`String`, `BufferedImage`, `Path`)
- `O` is the domain output type (`List<Classification>`, `Transcription`, etc.)
- `run()` is `final` — the pipeline sequence is not negotiable
- You wire preprocessing and postprocessing in your constructor or builder

### InferenceContext

```java
public record InferenceContext<I>(
    I input,
    Map<String, Tensor> preprocessed,
    Map<String, Tensor> outputs
) {}
```

The postprocessor receives the full context — not just the output tensors. This is essential when postprocessing needs information from the original input (e.g., original image dimensions for rescaling bounding boxes back to pixel coordinates).

### Preprocessor and Postprocessor

Both are `@FunctionalInterface`:

```java
@FunctionalInterface
public interface Preprocessor<I, O> {
    O process(I input);
}

@FunctionalInterface
public interface Postprocessor<I, O> {
    O process(I input);
}
```

They support composition via `andThen()` and provide a static `identity()` factory for no-op stages.

## Vision wrappers: ImageTransformPipeline

For image-based models, `ImageTransformPipeline` handles the `BufferedImage → Tensor` conversion. It composes image transforms (resize, center crop, normalize) and produces a correctly shaped float tensor.

```mermaid
flowchart TD
    A["BufferedImage"]

    subgraph pipeline ["ImageTransformPipeline"]
        B["Resize (e.g. 224x224)"]
        C["Center crop (optional)"]
        D["Extract RGB pixels"]
        E["Normalize<br>(pixel/255 - mean) / std"]
        F["Arrange into layout<br>NCHW or NHWC"]
        B --> C --> D --> E --> F
    end

    G["Tensor — shape: 1, 3, H, W"]

    A --> B
    F --> G
```

### ImageNet preset

For models trained on ImageNet (ResNet, VGG, etc.):

```java
ImageTransformPipeline pipeline = ImageTransformPipeline.imagenet(224);
// mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
// NCHW layout, size 224×224
```

### Custom pipeline

For models with different normalization (EfficientNet, YOLO, etc.), use the builder:

```java
ImageTransformPipeline pipeline = ImageTransformPipeline.builder()
    .resize(280)
    .mean(new float[]{127f/255, 127f/255, 127f/255})
    .std(new float[]{128f/255, 128f/255, 128f/255})
    .layout(ImageLayout.NHWC)
    .build();
```

### Auto-detection from model

The `AbstractImageClassifier.detectPipeline()` helper reads the model's input shape from the ONNX session and auto-configures the pipeline:

- Detects input dimensions → sets resize target
- Detects channel position → sets NCHW or NHWC layout
- Applies the normalization constants you provide

This means adding a new image classifier often requires only specifying the correct mean/std values — the rest is auto-detected.

## Anatomy of a wrapper

Here's the typical structure, using `ResNetClassifier` as a reference:

### 1. Extend the right base class

```java
public class ResNetClassifier extends AbstractImageClassifier {
    // AbstractImageClassifier extends AbstractInferenceTask<BufferedImage, List<Classification>>
    // and implements ImageClassifier (which extends Classifier<BufferedImage, Classification>)
}
```

Choose your base:

| Base class | When to use |
|------------|-------------|
| `AbstractInferenceTask<I, O>` | Any task — most flexible |
| `AbstractImageClassifier` | Image classification (provides `classify()` methods, top-K, label mapping) |
| Direct interface implementation | Stateful models (e.g., `SileroVadDetector` manages hidden state across frames) |

### 2. Define the builder

Every builder offers the same three shared options, then the task's own options, then `build()`:

```java
try (ResNetClassifier classifier = ResNetClassifier.builder()
        .modelId("inference4j/resnet50-v1-7")     // sensible default; any id the ModelSource understands
        .modelSource(new LocalModelSource(dir))   // defaults to HuggingFace
        .sessionOptions(opts -> opts.addCoreML()) // ONNX Runtime options for the model's sessions
        // ... task-specific options: labels, preprocessor, inputName, topK ...
        .build()) {
    classifier.classify(image);
}
```

`build()` validates the options, opens the model directory through the `ModelSource`, checks that every required
file is there (failing with a `ModelSourceException` that names the missing file), opens the ONNX sessions, loads
the companion files the options did not supply (labels, vocabulary, config), and closes everything it opened if any
step fails. Start from the builder of the closest existing wrapper, such as `DepthAnythingEstimator.Builder`, and
copy its structure: the shared loading support it extends is internal to inference4j and may change between
releases.

Key conventions:

- **Default model ID** — every wrapper has a sensible default pointing to the `inference4j` HuggingFace org
- **Public options only** — the builder exposes `modelId`, `modelSource`, `sessionOptions` and task options; never
  a way to pass in an `InferenceSession`
- **Auto-load resources** — labels, vocabulary, config are loaded from the model directory in `build()`, unless set
  on the builder
- **Tests use fixtures** — tests build the wrapper from a tiny ONNX fixture in `src/test/resources/fixtures`
  through the public builder

### 3. Wire preprocessing

For vision, the preprocessor converts a `BufferedImage` into a named tensor map:

```java
// In the constructor or builder
Preprocessor<BufferedImage, Map<String, Tensor>> preprocessor =
    image -> Map.of(inputName, imageTransformPipeline.process(image));
```

For NLP, tokenize text into input ID and attention mask tensors:

```java
Preprocessor<String, Map<String, Tensor>> preprocessor = text -> {
    EncodedInput encoded = tokenizer.encode(text, maxLength);
    return Map.of(
        "input_ids", Tensor.of(encoded.inputIds()),
        "attention_mask", Tensor.of(encoded.attentionMask())
    );
};
```

### 4. Wire postprocessing

The postprocessor receives `InferenceContext<I>` — giving access to both the raw output tensors and the original input:

```java
Postprocessor<InferenceContext<BufferedImage>, List<Classification>> postprocessor =
    ctx -> {
        float[] logits = ctx.outputs().get("output").toFloats();
        float[] probs = outputOperator.apply(logits);  // softmax
        int[] topIndices = MathOps.topK(probs, topK);
        return Arrays.stream(topIndices)
            .mapToObj(i -> new Classification(labels.get(i), i, probs[i]))
            .toList();
    };
```

## Utilities available

| Utility | Package | Purpose |
|---------|---------|---------|
| `ImageTransformPipeline` | `io.github.inference4j.preprocessing.image` | BufferedImage → Tensor with resize, normalize, layout |
| `ImagePixels` | `io.github.inference4j.preprocessing.image` | Read packed RGB pixels from a `BufferedImage` without `getRGB` lightening grayscale images |
| `WordPieceTokenizer` | `io.github.inference4j.tokenizer` | Text → token IDs (BERT-family models) |
| `BpeTokenizer` | `io.github.inference4j.tokenizer` | Byte-level BPE for CLIP/GPT-2 family |
| `MathOps` | `io.github.inference4j.processing` | `softmax`, `sigmoid`, `topK`, `nms`, `ctcGreedyDecode`, `cxcywh2xyxy` |
| `OutputOperator` | `io.github.inference4j.processing` | Pre-built activations: `softmax()`, `sigmoid()`, `identity()` |
| `Labels` | `io.github.inference4j.preprocessing.image` | Label sets with presets: `Labels.imagenet()`, `Labels.coco()` |
| `AudioLoader` | `io.github.inference4j.preprocessing.audio` | WAV file loading |
| `AudioProcessor` | `io.github.inference4j.preprocessing.audio` | Resample, normalize audio |
| `Vocabulary` | `io.github.inference4j.preprocessing.audio` | Load vocab.json for CTC models |
| `ModelConfig` | `io.github.inference4j.preprocessing.text` | Parse HuggingFace config.json (`id2label`, `problem_type`) |
| `InferenceSession.run(inputs, outputNames)` | `io.github.inference4j` | Compute and copy only the named outputs |
| `InferenceSession.runNative` / `NativeTensors` | `io.github.inference4j` | Keep outputs in ONNX Runtime memory and pass them to the next run, for models that run step by step (e.g. a key/value cache); copy out only what Java needs with `copy(name)` |

## Checklist for a new wrapper

1. **Identify the model's contract** — input tensor names, shapes, normalization, output format
2. **Choose a base class** — `AbstractInferenceTask`, `AbstractImageClassifier`, or direct interface implementation
3. **Implement preprocessing** — convert the domain input to the tensors the model expects
4. **Implement postprocessing** — convert output tensors to a meaningful Java result type
5. **Add a builder** with `modelId`, `modelSource`, `sessionOptions`, and task-specific options
6. **Host the ONNX model** under the `inference4j` HuggingFace org with required companion files
7. **Write tests** — unit tests against a tiny ONNX fixture, integration tests with the real model
8. **Add Spring Boot auto-configuration** if the wrapper should be available as a managed bean

!!! tip "Sharing your wrapper"
    If you intend to share your wrapper or model with the community, please follow the [Contributing Guide](https://github.com/inference4j/inference4j/blob/main/CONTRIBUTING.md) for instructions on how to submit a pull request and host the model on the [inference4j HuggingFace org](https://huggingface.co/inference4j).
