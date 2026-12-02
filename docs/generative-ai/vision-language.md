# Vision-Language Models

Ask questions about images and get text answers with `VisionLanguageModel`.

## Models

| Preset | Model | Size | License | Notes |
|--------|-------|------|---------|-------|
| `ModelSources.phi3Vision()` | Phi-3.5 Vision Instruct (4.2B) | ~3.3 GB | MIT | Fixed image grid, so the image token count is bounded |
| `ModelSources.qwen3Vl2B()` | Qwen3-VL-2B Instruct (2B) | ~1.4 GB | Apache-2.0 (training data not disclosed) | Smaller and faster; reads text in images well. Images are limited to ~1.3 megapixels, see [Image size](#image-size) |

Both run on the same API; switching is a one-line change.

See the [overview](introduction.md) for background on how autoregressive generation
differs from single-pass inference.

## Quick example

```java
try (var vision = VisionLanguageModel.builder()
        .model(ModelSources.phi3Vision())
        .build()) {
    GenerationResult result = vision.generate(
            new VisionInput(Path.of("cat.jpg"), "Describe this image."));
    System.out.println(result.text());
}
```

Phi-3.5 Vision answers:

```
The image shows a close-up of an orange tabby cat with a white collar.
The cat's eyes are green, and it has a neutral expression. The background
is blurred, with hints of a red object and a green plant.
```

## Full example

```java
import io.github.inference4j.generation.GenerationResult;
import io.github.inference4j.genai.ModelSources;
import io.github.inference4j.genai.vision.VisionInput;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import java.nio.file.Path;

public class ImageDescription {
    public static void main(String[] args) {
        Path image = Path.of("cat.jpg");

        try (var vision = VisionLanguageModel.builder()
                .model(ModelSources.phi3Vision())
                .build()) {

            // Describe an image
            GenerationResult description = vision.generate(
                    new VisionInput(image, "Describe this image."));
            System.out.println(description.text());

            // Ask a question about it
            GenerationResult answer = vision.generate(
                    new VisionInput(image, "What colors are prominent in this image?"));
            System.out.println(answer.text());
        }
    }
}
```

<figure markdown="span">
  ![Screenshot from showcase app](../assets/images/phi-vision.png)
  <figcaption>Screenshot from showcase app</figcaption>
</figure>

## Streaming

Pass a `Consumer<String>` to receive tokens as they are generated:

```java
try (var vision = VisionLanguageModel.builder()
        .model(ModelSources.phi3Vision())
        .build()) {
    vision.generate(
            new VisionInput(Path.of("cat.jpg"), "Describe this image."),
            token -> System.out.print(token));
}
```

## Builder options

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.model(GenerativeModel)` | `GenerativeModel` | — | Preconfigured model from `ModelSources` |
| `.modelId(String)` | `String` | — | HuggingFace model ID (requires `.chatTemplate()`) |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.chatTemplate(ChatTemplate)` | `ChatTemplate` | — | Prompt formatting (must include the model's image placeholder) |
| `.maxLength(int)` | `int` | preset default: `2048` for Qwen3-VL-2B, `4096` for Phi-3.5 Vision; `4096` otherwise | Maximum total sequence length (image tokens + prompt + answer). Memory for the full length is reserved on every call, see [Memory](#memory) |
| `.temperature(double)` | `double` | `0.0` | Sampling temperature (0 = greedy, whatever the model's `genai_config.json` says) |
| `.topK(int)` | `int` | `0` (unset) | Top-K sampling; when sampling and unset, the value in `genai_config.json` applies (a `top_k` of 1 in a greedy-by-default config, as in Phi-3.5 Vision, becomes 50) |
| `.topP(double)` | `double` | `0.0` (unset) | Nucleus sampling; when sampling and unset, the value in `genai_config.json` applies |
| `.intraOpThreads(int)` | `int` | all cores | Threads per ONNX Runtime session. Applied as an overlay on the model's `genai_config.json`; the files on disk are not changed |

## Methods

| Method | Description |
|--------|-------------|
| `generate(VisionInput)` | Generate text from an image and prompt |
| `generate(VisionInput, Consumer)` | Generate with token streaming |

## Image size

Image tokens count against `maxLength`, together with the prompt and the answer.

- **Phi-3.5 Vision** cuts the image into a fixed grid of crops (about 2,500 tokens), so even a large photo stays
  within its default `maxLength` of 4096.
- **Qwen3-VL** keeps the image's resolution: one token per 32×32 pixel block. The `inference4j/qwen3-vl-2b-instruct`
  mirror resizes images to at most 1,310,720 pixels (about 1,280 tokens), so a phone photo fits and prefill takes
  seconds on a CPU, within its default `maxLength` of 2048. Upstream allows 12.8 megapixels (about 12,500 tokens): a
  12 MP photo then exceeds any practical `maxLength`, and with a high enough limit the CPU prefill runs for minutes. To use a different limit, download the model to a
  local directory, change `max_pixels` in `processor_config.json`, and load it with `.modelSource(...)` and
  `.chatTemplate(...)`.

Measured with Qwen3-VL-2B on an Apple M4 Pro, 4 threads:

| Image | Image tokens | Prefill |
|-------|--------------|---------|
| 640×480 | 300 | 2.2 s |
| 1280×960 | 1,200 | 13.5 s |
| 4000×3000 (resized) | ~1,230 | 14.0 s |

After prefill, Qwen3-VL-2B generates about 80 to 100 tokens per second on the same machine.

## Memory

Memory is almost entirely native: onnxruntime-genai and ONNX Runtime hold it outside the JVM heap, and the same
model run from Python uses within about 5% of the same amount. The Java heap stays around 20 MB, so `-Xmx` does not
change it. For Qwen3-VL-2B the footprint is made of:

| Part | Size |
|------|------|
| Weights (INT4) | ~1.3 GB, held from load until `close()` |
| Key/value cache | Reserved for the full `maxLength` on every call: ~0.22 MB per token, ~450 MB at the preset's default 2048 |
| Vision encoder | ~0.6 MB per image token |
| Prompt processing | ~0.8 MB per prompt token (image tokens included) |

Peak resident memory measured with Qwen3-VL-2B, Apple M4 Pro, 4 threads, `maxLength` 2048 (the preset's default):

| Image | Image tokens | Peak memory |
|-------|--------------|-------------|
| 320×320 | 100 | 2.1 GB |
| 640×480 | 300 | 2.5 GB |
| 800×1000 | 775 | 3.2 GB |
| 1280×960 | 1,200 | 3.9 GB |

The levers, in order of effect:

- **Image size.** Each image token costs about 1.4 MB at its peak; a smaller `max_pixels` (see [Image size](#image-size)) or
  smaller input images lower it directly.
- **`maxLength`.** Keep it close to the image tokens, the prompt and the longest answer you expect. Raising it to 4096
  adds about 450 MB to every call.
- **One instance per process.** Each `VisionLanguageModel` holds its own weights; reuse one instance across calls.
  Calls on one instance run one at a time.

Memory is returned to the operating system lazily, so a long-running process can show a resident size above what is
in use after calls with large images; it is reused by later calls.

## How it works

Both presets are **decoder-only** vision-language models. Unlike Whisper (encoder-decoder), they interleave image
tokens with text tokens in a single sequence:

1. A vision encoder turns the image into visual embeddings
2. A projector maps them into the language model's token space
3. The decoder processes interleaved image + text tokens autoregressively

```mermaid
flowchart LR
    A["Image file"] --> B["onnxruntime-genai<br>vision encoder → projector → decoder"]
    C["Text prompt"] --> B
    B --> D["GenerationResult"]
```

All heavy lifting — image preprocessing, vision encoding, embedding projection,
autoregressive decoding, KV cache — is handled natively by onnxruntime-genai.

## Custom models

For a custom vision-language model, provide a model source and chat template:

```java
try (var vision = VisionLanguageModel.builder()
        .modelId("my-org/my-vision-model")
        .chatTemplate(msg ->
                "<|user|>\n<|image_1|>\n" + msg + "\n<|end|>\n<|assistant|>\n")
        .build()) {
    vision.generate(new VisionInput(Path.of("photo.jpg"), "Describe this image."));
}
```

The chat template must include the model's image placeholder where the image embeddings should be inserted: Phi-3
Vision uses `<|image_1|>`, Qwen-VL models use `<|vision_start|><|image_pad|><|vision_end|>`. The
`MultiModalProcessor` handles the substitution internally.

## Tips

- `temperature(0.0)` (default) gives deterministic, greedy decoding — best for factual descriptions. This holds even
  for models whose `genai_config.json` turns sampling on, such as Qwen3-VL.
- Use higher `maxLength` for detailed descriptions and lower values for short answers.
- The models download on first use: ~3.3 GB for Phi-3.5 Vision, ~1.4 GB for Qwen3-VL-2B (both INT4 quantized).
- Reuse `VisionLanguageModel` instances — each one holds three ONNX models in memory (vision encoder, embedding projector, text decoder).
