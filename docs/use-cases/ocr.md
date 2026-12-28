# OCR (Text Recognition)

Find the lines of text in an image and read them, locally, with PaddleOCR's PP-OCRv6 models. Each line comes back
with its text, a confidence and its outline in the image, in reading order. For handwriting, the pipeline takes a
TrOCR recognizer instead: see [Handwriting](#handwriting).

## Quick example

```java
try (var ocr = OcrPipeline.builder().build()) {
    for (TextLine line : ocr.read(Path.of("receipt.jpg"))) {
        System.out.println(line.text());
    }
}
```

## Full example

```java
import io.github.inference4j.vision.OcrPipeline;
import io.github.inference4j.vision.TextLine;
import java.nio.file.Path;
import java.util.List;

public class ReadReceipt {
    public static void main(String[] args) {
        try (var ocr = OcrPipeline.builder()
                .minConfidence(0.5f)          // drop lines the recognizer is unsure about
                .build()) {
            List<TextLine> lines = ocr.read(Path.of("receipt.jpg"));
            for (TextLine line : lines) {
                System.out.printf("%-40s %.2f  at %s%n",
                    line.text(), line.confidence(), line.region().box());
            }
        }
    }
}
```

## How it works

Recognition models read **one line at a time**: they resize their input to a fixed height (48 pixels), so a whole
page given to them directly produces nothing useful. `OcrPipeline` therefore runs two models:

1. **Detect**: `PaddleTextDetector` finds every line of text, including rotated ones, as a four-corner outline.
2. **Crop**: `QuadCrop` cuts each outline out of the image as an upright rectangle (a perspective transform); a crop
   much taller than wide, such as vertical text, is turned 90°.
3. **Recognize**: `PaddleTextRecognizer` reads each crop and returns its text and confidence.

Lines are returned top to bottom, then left to right.

## Models

| Preset | Detector | Recognizer | Total size | Notes |
|--------|----------|------------|------------|-------|
| `small()` (default) | `inference4j/pp-ocrv6-small-det` | `inference4j/pp-ocrv6-small-rec` | ~31 MB | Dictionary of 18,708 characters: Latin scripts, Chinese, Japanese, symbols |
| `tiny()` | `inference4j/pp-ocrv6-tiny-det` | `inference4j/pp-ocrv6-tiny-rec` | ~6 MB | Dictionary of 6,904 characters; a little less accurate |

Both are mirrors of PaddlePaddle's official ONNX exports (Apache-2.0). To use the tiny models:

```java
try (var ocr = OcrPipeline.builder()
        .detector(PaddleTextDetector.tiny().build())
        .recognizer(PaddleTextRecognizer.tiny().build())
        .build()) {
    ocr.read(image);
}
```

## Builder options

### `OcrPipeline.builder()`

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.detector(TextDetector)` | `TextDetector` | `PaddleTextDetector.small()` | Finds the text regions |
| `.recognizer(TextRecognizer)` | `TextRecognizer` | `PaddleTextRecognizer.small()` | Reads each region; a `TrOcrRecognizer` reads [handwriting](#handwriting) |
| `.minConfidence(float)` | `float` | `0` | Lines read with a lower confidence are left out; empty lines always are |

Closing the pipeline closes both stages.

### `PaddleTextDetector`

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | `inference4j/pp-ocrv6-small-det` | HuggingFace model ID |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config |
| `.threshold(float)` | `float` | `0.3` | Probability above which a pixel of the model's map counts as text |
| `.boxThreshold(float)` | `float` | `0.6` | Minimum mean probability inside a line for it to be kept |
| `.unclipRatio(float)` | `float` | `1.5` | How far lines are expanded beyond the model's shrunken text core |
| `.maxCandidates(int)` | `int` | `3000` | Maximum candidate areas examined per image |
| `.minSide(int)` | `int` | `64` | Images with a shorter side below this are scaled up |
| `.maxSide(int)` | `int` | `4000` | Images with a longer side above this are scaled down |

The defaults are those of the `paddleocr` Python package's OCR pipeline. Images otherwise keep their own size
(rounded to multiples of 32), so small text in large images stays readable, at the cost of time on large images.

### `PaddleTextRecognizer`

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | `inference4j/pp-ocrv6-small-rec` | HuggingFace model ID; the directory needs `model.onnx` and `inference.yml` |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config |

## Result types

`TextLine` is a record with:

| Field | Type | Description |
|-------|------|-------------|
| `text()` | `String` | The recognized text |
| `confidence()` | `float` | The recognizer's confidence (0.0 to 1.0): the mean probability of the characters read |
| `region()` | `TextRegion` | Where the line is: `box()` (axis-aligned) and `polygon()` (four corners, clockwise from the top-left) |

`TextRecognizer.recognize(BufferedImage)` returns a `RecognizedText(text, confidence)` for one line image. With a
`TrOcrRecognizer`, the confidence is the mean probability of the tokens read.

## Using the stages separately

The detector and the recognizer are ordinary tasks, so each can be used alone, for example to find where text is
without reading it, or to read crops you already have:

```java
try (var detector = PaddleTextDetector.small().build();
     var recognizer = PaddleTextRecognizer.small().build()) {
    for (TextRegion region : detector.detect(page)) {
        RecognizedText text = recognizer.recognize(QuadCrop.crop(page, region.polygon()));
    }
}
```

`CraftTextDetector` also fits `OcrPipeline.builder().detector(...)`. CRAFT finds words or word groups rather than
whole lines, so each word is read separately (see [Text Detection](text-detection.md)).

## Handwriting

The PP-OCRv6 recognizers are trained on printed text. To read handwriting, give the pipeline a `TrOcrRecognizer`:

```java
try (var ocr = OcrPipeline.builder()
        .recognizer(TrOcrRecognizer.smallHandwritten().build())
        .build()) {
    for (TextLine line : ocr.read(Path.of("letter.jpg"))) {
        System.out.println(line.text());
    }
}
```

The detector still finds the lines; only the reading changes. A line image you already have can be read directly:

```java
try (var recognizer = TrOcrRecognizer.smallHandwritten().build()) {
    RecognizedText line = recognizer.recognize(lineImage);
}
```

[TrOCR](https://arxiv.org/abs/2109.10282), from Microsoft, is a transformer with two halves. An image encoder looks
at the whole line once, resized to 384 × 384 pixels. A text decoder then writes the line token by token, each
choice depending on the image and on the text written so far, which is what lets it read joined-up and irregular
writing. It is also why TrOCR is slower than the PaddleOCR recognizers, which read a line in a single pass, and
why its models are larger. TrOCR reads English only.

### Models

| Preset | Model | Size | Fine-tuned on |
|--------|-------|------|---------------|
| `smallHandwritten()` (default) | `inference4j/trocr-small-handwritten` | 405 MB | Handwriting (IAM) |
| `baseHandwritten()` | `inference4j/trocr-base-handwritten` | 2.7 GB | Handwriting (IAM) |
| `smallPrinted()` | `inference4j/trocr-small-printed` | 405 MB | Printed receipts (SROIE) |
| `basePrinted()` | `inference4j/trocr-base-printed` | 2.7 GB | Printed receipts (SROIE) |

- **Small or base.** The base model makes about a fifth fewer mistakes on handwriting (see
  [Accuracy on handwriting](#accuracy-on-handwriting)) and takes about four times as long: 0.74 s for a handwritten
  line against 0.18 s, on a desktop CPU (Intel Core i5-12400) with four ONNX Runtime threads. A longer line takes
  more decoder steps. `PaddleTextRecognizer.small()` reads the same lines in 0.02 s each.
- **Printed text.** The printed presets were fine-tuned on scanned receipts transcribed in capitals, and they
  answer in capitals whatever the case of the text. For printed text in general, the default PP-OCRv6 recognizer
  is the better choice: it keeps case, is much faster and reads other scripts.
- **Licenses.** The weights are MIT-licensed. The handwritten models were fine-tuned on the
  [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) and the printed ones on
  [SROIE](https://rrc.cvc.uab.es/?ch=13) receipts, both published for research; check that this suits your use.

### `TrOcrRecognizer` options

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `.modelId(String)` | `String` | `inference4j/trocr-small-handwritten` | HuggingFace model ID; the directory is an Optimum `image-to-text-with-past` export, see [Other TrOCR checkpoints](#other-trocr-checkpoints) |
| `.modelSource(ModelSource)` | `ModelSource` | `HuggingFaceModelSource` | Model resolution strategy |
| `.sessionOptions(SessionConfigurer)` | `SessionConfigurer` | default | ONNX Runtime session config, applied to the encoder and both decoders |
| `.maxNewTokens(int)` | `int` | `64` | The most tokens a line is read as. A word is one or two tokens; the longest handwritten line of the evaluation below took 25 |
| `.grayscale(boolean)` | `boolean` | `true` | Turns the line gray before reading it, see [Colored ink](#colored-ink) |
| `.tokenizerProvider(TokenizerProvider)` | `TokenizerProvider` | `UnigramTokenizer.provider()` | The tokenizer of the checkpoint; the presets set theirs, see [Other TrOCR checkpoints](#other-trocr-checkpoints) |

One recognizer can be shared by several threads. It reads one line at a time, because the decoder keeps a
key/value cache while it writes a line; build one recognizer per thread to read in parallel.

### What comes back

- **Text.** The handwritten models write punctuation the way their training data transcribes it, as separate
  words: `Call me when you arrive .` To close the gaps:
  `line.text().replaceAll(" ([.,;:!?])", "$1")`.
- **Confidence.** The mean probability of the tokens read, from 0 to 1. TrOCR always writes something, even for
  a crop with no text in it, so a threshold is the way to drop such lines: in the evaluation below, 99% of the
  handwritten lines scored above 0.6, while blank and noisy crops scored below 0.45. `minConfidence(0.5f)` on the
  pipeline separates the two.

### Colored ink

The models were fine-tuned on gray scans, and the two small ones depend on it: given blue ink or yellowed paper
they return fluent nonsense. In gray, the same lines read correctly, so `TrOcrRecognizer` turns every line gray
first. An image that is already gray is not changed.

| Line, in a handwriting font | `smallHandwritten()` in color | `smallHandwritten()` in gray (default) |
|-----------------------------|-------------------------------|----------------------------------------|
| Black ink, white paper | correct | correct |
| Blue ink, white paper | `a b c d e f g h i j` | correct |
| Black ink, yellowed paper | `to assess any appropriate to its risks by charter .` | correct |

The base models read all of these in color too. Turn the conversion off with `.grayscale(false)` only for a model
fine-tuned on color images.

### Accuracy on handwriting

On 500 lines sampled from the test set of the IAM Handwriting Database (English handwriting, 128 pixels high),
reading each line image directly:

| Recognizer | Character error rate | Ignoring spaces |
|------------|----------------------|-----------------|
| `TrOcrRecognizer.smallHandwritten()` | 6.0% | 6.5% |
| `TrOcrRecognizer.baseHandwritten()` | 4.6% | 5.0% |
| `PaddleTextRecognizer.small()` | 15.3% | 14.2% |

The error rate is the edit distance to the dataset's transcription over its length, summed over the lines. The
transcriptions write punctuation as separate words, which TrOCR learned from them and PP-OCRv6 did not, so the
last column compares the texts with all spaces removed.

inference4j reads each of the 500 lines with the same text as Hugging Face `transformers` running the original
PyTorch checkpoint with greedy decoding, for all four presets, and with confidences within 0.0001. The TrOCR
authors report 4.22% (small) and 3.42% (base) on the full test set with beam search, which inference4j does not
use.

### Other TrOCR checkpoints

Any TrOCR checkpoint exported with [Optimum](https://huggingface.co/docs/optimum) loads the same way, for
example the large models or one fine-tuned on your own handwriting:

```bash
optimum-cli export onnx --model microsoft/trocr-large-handwritten --task image-to-text-with-past trocr-large-handwritten
```

```java
try (var recognizer = TrOcrRecognizer.builder()
        .modelSource(new LocalModelSource(Path.of("/models")))      // loads /models/trocr-large-handwritten
        .modelId("trocr-large-handwritten")
        .tokenizerProvider(DecodingBpeTokenizer.provider())         // base and large checkpoints
        .build()) {
    recognizer.recognize(lineImage);
}
```

Checkpoints derived from the base and large models use RoBERTa's tokenizer (`vocab.json` and `merges.txt`), hence
`DecodingBpeTokenizer.provider()`. Those derived from the small models use SentencePiece (`tokenizer.json`), the
default.

## Measured accuracy

On five test pages (a document with a rotated line, a slightly rotated JPEG receipt, colored signage with a tilted
line, a small-font screenshot, and a blurred, noisy scan: 31 lines in total), with known ground truth:

| Preset | Character accuracy | Word accuracy | Median time per page |
|--------|--------------------|---------------|----------------------|
| `small()` | 100% | 100% | 133 ms |
| `tiny()` | 99.8% | 98.6% | 84 ms |

Times are on a laptop CPU with four ONNX Runtime threads, for pages of 900 × 420 to 1200 × 820 pixels.

inference4j reproduces PaddleOCR's own processing step by step, including OpenCV's integer and single-precision
rounding, which decides where box edges fall:

- **Against PaddleOCR's Python processing on the same ONNX models:** identical text on all 31 lines, box corners
  identical or within one pixel, confidences within 0.0004.
- **Against the `paddleocr` package:** identical text on all 31 lines. That package runs Paddle's own inference
  engine on Paddle-format weights, so its boxes differ by up to a few pixels and its confidences by a few hundredths.

## Limits

- **No orientation correction.** Upside-down lines and rotated pages are not turned upright; PaddleOCR's optional
  orientation classifiers are not included.
- **Handwriting needs TrOCR.** The default recognizer reads printed text; see [Handwriting](#handwriting), which
  is English only.
- **Lines, not layout.** Columns, tables and paragraphs are not reconstructed; lines come back in reading order.
