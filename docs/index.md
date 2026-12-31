---
hide:
  - toc
---

<div class="i4j-hero" markdown="1">
<span class="i4j-hero__eyebrow">Local AI for Java · Zero Python</span>
<h1>Run AI models in Java. Three lines of code.</h1>
<p class="i4j-hero__lead">Type-safe, inference-only wrappers built on ONNX Runtime. Pass a <code>String</code>, <code>BufferedImage</code>, or <code>Path</code> — get Java objects back. No API keys, no network calls, no Python sidecar.</p>
<div class="i4j-hero__actions" markdown="1">

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Try Live Showcase ↗](https://showcase.inference4j.dev/){ .md-button }
[Supported models](reference/supported-models.md){ .md-button }

</div>
<p class="i4j-hero__note">Live showcase note: the first request per model warms up on CPU in a few seconds; subsequent runs are instant.</p>
<div class="i4j-badges">
<span class="i4j-badge">Java 17+</span>
<span class="i4j-badge">ONNX Runtime 1.32</span>
<span class="i4j-badge">Spring Boot 4</span>
<span class="i4j-badge">Quarkus Native</span>
<span class="i4j-badge">Micronaut 4</span>
<span class="i4j-badge">LangChain4j</span>
<span class="i4j-badge">Apache 2.0</span>
</div>
</div>

## See it in action

This is a small sample of what `inference4j` runs locally on CPU — explore **27+ models** across the
[use-case guides](use-cases/sentiment-analysis.md) and [supported models reference](reference/supported-models.md).
Click any screenshot to zoom.

<div class="i4j-player" data-i4j-player tabindex="0" markdown="1">

<div class="i4j-player__bar">
<div class="i4j-tabs" role="tablist" aria-label="Demo categories">
<button type="button" id="i4j-tab-nlp" class="i4j-tab is-active" role="tab" aria-selected="true" aria-controls="i4j-panel-nlp" data-i4j-tab="nlp">NLP <span class="i4j-tab__count">(4)</span></button>
<button type="button" id="i4j-tab-vision" class="i4j-tab" role="tab" aria-selected="false" aria-controls="i4j-panel-vision" data-i4j-tab="vision">Vision <span class="i4j-tab__count">(4)</span></button>
<button type="button" id="i4j-tab-audio" class="i4j-tab" role="tab" aria-selected="false" aria-controls="i4j-panel-audio" data-i4j-tab="audio">Audio <span class="i4j-tab__count">(3)</span></button>
</div>
<span class="i4j-player__hint">Use tabs, arrows, or ← / → keys · click image to zoom</span>
</div>

<!-- ───────── NLP ───────── -->
<div id="i4j-panel-nlp" class="i4j-panel is-active" role="tabpanel" aria-labelledby="i4j-tab-nlp" data-i4j-panel="nlp" markdown="1">
<div class="i4j-slide-nav">
<div class="i4j-dots">
<button type="button" class="i4j-dot is-active" data-i4j-dot>Decision Model</button>
<button type="button" class="i4j-dot" data-i4j-dot>PII Redaction</button>
<button type="button" class="i4j-dot" data-i4j-dot>Prompt Guardrail</button>
<button type="button" class="i4j-dot" data-i4j-dot>Text-to-SQL</button>
</div>
<div class="i4j-arrows">
<button type="button" class="i4j-arrow" data-i4j-prev aria-label="Previous slide">&larr;</button>
<span class="i4j-counter" data-i4j-counter>1 / 4</span>
<button type="button" class="i4j-arrow" data-i4j-next aria-label="Next slide">&rarr;</button>
</div>
</div>

<div class="i4j-slide is-active" data-i4j-slide markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Decision Model — GLiClass v4 Edge evaluating 3 typed questions in 220 ms">
<img src="assets/images/player/nlp-decision.webp" alt="Decision Model evaluating Choice, Yes/No, and Scale questions with calibrated probabilities" loading="eager">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Structured Decision Models</h3>
<p>Replace brittle LLM routing prompts with calibrated <strong>Choice</strong>, <strong>Yes / No</strong>, and <strong>Scale</strong> answers evaluated locally via GLiClass v4 Edge.</p>
<div class="i4j-highlights">
<span class="i4j-pill">GLiClass v4 Edge</span>
<span class="i4j-pill">~220 ms CPU</span>
<span class="i4j-pill">Apache-2.0</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Decision guide →](use-cases/decision-models.md)
[Try live ↗](https://showcase.inference4j.dev/decision.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var model = GliclassDecisionModel.builder().build()) {
    ChoiceAnswer team = model.decide(ticket,
        ChoiceQuestion.of("Which team should own this?",
            "engineering", "billing", "account", "security"));
    // engineering (98.5%)
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="PII Detection & Redaction — GLiNER PII finding 5 entity types in 15 ms">
<img src="assets/images/player/nlp-pii.webp" alt="PII detection highlighting names, emails, phone numbers, credit cards, and addresses" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Zero-Shot PII Detection &amp; Redaction</h3>
<p>Scrub names, emails, phone numbers, card numbers, and custom entity types in-process before text ever leaves your JVM.</p>
<div class="i4j-highlights">
<span class="i4j-pill">GLiNER PII</span>
<span class="i4j-pill">15 ms CPU</span>
<span class="i4j-pill">LangChain4j Ready</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Zero-shot NER guide →](use-cases/zero-shot-ner.md)
[Try live ↗](https://showcase.inference4j.dev/pii.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var ner = GlinerEntityRecognizer.builder().build()) {
    List<NamedEntity> entities = ner.recognize(
        "Alice Johnson paid INV-2024-0042 to Acme Corp.",
        List.of("person", "organization", "invoice id"));
    // Alice Johnson (person), Acme Corp (organization), ...
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Prompt-Injection Guardrail — catching hidden document instructions in 15 ms">
<img src="assets/images/player/nlp-guardrail.webp" alt="Prompt injection detector flagging an indirect injection hidden in a quarterly report" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Prompt-Injection Guardrails</h3>
<p>Screen user prompts and retrieved RAG documents for hidden jailbreaks or override instructions before they reach your LLM.</p>
<div class="i4j-highlights">
<span class="i4j-pill">DeBERTa-v3</span>
<span class="i4j-pill">15 ms CPU</span>
<span class="i4j-pill">Zero Egress</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Guardrails guide →](use-cases/guardrails.md)
[Try live ↗](https://showcase.inference4j.dev/prompt-injection.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var guard = DebertaPromptInjectionDetector.builder().build()) {
    InjectionCheck check = guard.check(userInput);
    if (check.isInjection()) {
        throw new SecurityException("Prompt injection blocked");
    }
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Text-to-SQL — T5-large generating and executing SQL live against H2">
<img src="assets/images/player/nlp-text2sql.webp" alt="Text to SQL generating a GROUP BY query and executing it against the Chinook database" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Text-to-SQL</h3>
<p>Translate natural-language questions directly into SQL against your database schema — streaming tokens at 40+ tok/s on CPU.</p>
<div class="i4j-highlights">
<span class="i4j-pill">T5-large</span>
<span class="i4j-pill">0.7 s CPU</span>
<span class="i4j-pill">Streaming</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Text-to-SQL guide →](use-cases/text-to-sql.md)
[Try live ↗](https://showcase.inference4j.dev/text2sql.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var sqlGen = T5SqlGenerator.t5LargeSpider().build()) {
    String sql = sqlGen.generateSql(
        "List the top 5 artists by number of albums",
        spiderSchema);
}
```

</div>
</div>
</div>
</div>

<!-- ───────── Vision ───────── -->
<div id="i4j-panel-vision" class="i4j-panel" role="tabpanel" aria-labelledby="i4j-tab-vision" data-i4j-panel="vision" hidden markdown="1">
<div class="i4j-slide-nav">
<div class="i4j-dots">
<button type="button" class="i4j-dot is-active" data-i4j-dot>Detect &amp; Segment</button>
<button type="button" class="i4j-dot" data-i4j-dot>Pose Estimation</button>
<button type="button" class="i4j-dot" data-i4j-dot>Handwriting OCR</button>
<button type="button" class="i4j-dot" data-i4j-dot>Depth Estimation</button>
</div>
<div class="i4j-arrows">
<button type="button" class="i4j-arrow" data-i4j-prev aria-label="Previous slide">&larr;</button>
<span class="i4j-counter" data-i4j-counter>1 / 4</span>
<button type="button" class="i4j-arrow" data-i4j-next aria-label="Next slide">&rarr;</button>
</div>
</div>

<div class="i4j-slide is-active" data-i4j-slide markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Detect & Segment — D-FINE finds objects, SAM 2.1 cuts out pixel-exact masks">
<img src="assets/images/player/vision-detect-segment.webp" alt="D-FINE object detection paired with SAM 2.1 pixel masks and transparent cutouts of a dog and cat" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Detect &amp; Segment</h3>
<p>Chain D-FINE object detection into SAM 2.1 box prompts to produce exact masks and transparent PNG cutouts in one pipeline.</p>
<div class="i4j-highlights">
<span class="i4j-pill">D-FINE + SAM 2.1</span>
<span class="i4j-pill">94 ms Detect</span>
<span class="i4j-pill">Exact Cutouts</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Segmentation guide →](use-cases/image-segmentation.md)
[Try live ↗](https://showcase.inference4j.dev/detect-and-segment.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
ImageFeatures features = sam.encode(image);
for (Detection d : detector.detect(image)) {
    SegmentationMask mask = sam.segment(features, Prompt.box(d.box()));
    BufferedImage cutout = mask.applyTo(image);
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Pose Detection — RTMO-s 17-keypoint skeletons and joint angles in 53 ms">
<img src="assets/images/player/vision-pose.webp" alt="RTMO-s pose estimation on taekwondo athletes with skeleton overlays and joint angles" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Pose Estimation &amp; Joint Angles</h3>
<p>Detect every person in a frame with 17 COCO body keypoints and measure real-time elbow, shoulder, hip, and knee angles.</p>
<div class="i4j-highlights">
<span class="i4j-pill">RTMO-s</span>
<span class="i4j-pill">53 ms CPU</span>
<span class="i4j-pill">Apache-2.0</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Pose guide →](use-cases/pose-detection.md)
[Try live ↗](https://showcase.inference4j.dev/pose-detection.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (PoseDetector detector = RtmoPoseDetector.builder().build()) {
    List<Pose> poses = detector.detect(Path.of("sparring.jpg"));
    Keypoint wrist = poses.get(0).keypoint(CocoJoint.LEFT_WRIST);
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Handwriting OCR — PaddleOCR line detection paired with TrOCR base">
<img src="assets/images/player/vision-handwriting-ocr.webp" alt="Handwritten notebook page detected and transcribed line by line with TrOCR" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Handwriting OCR</h3>
<p>Swap the recognizer in <code>OcrPipeline</code> to Microsoft TrOCR to transcribe cursive handwritten notes line by line.</p>
<div class="i4j-highlights">
<span class="i4j-pill">TrOCR</span>
<span class="i4j-pill">Pluggable Pipeline</span>
<span class="i4j-pill">25 Lines Read</span>
</div>
<div class="i4j-slide__links" markdown="1">

[OCR guide →](use-cases/ocr.md)
[Try live ↗](https://showcase.inference4j.dev/ocr.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var ocr = OcrPipeline.builder()
        .recognizer(TrOcrRecognizer.smallHandwritten().build())
        .build()) {
    for (TextLine line : ocr.read(Path.of("notes.jpg"))) {
        System.out.println(line.text());
    }
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Depth Estimation — Depth Anything V2 monocular depth map from a single photo">
<img src="assets/images/player/vision-depth.webp" alt="Street crosswalk photo alongside its Turbo-colored relative depth map" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Monocular Depth Estimation</h3>
<p>Estimate per-pixel relative depth from a single RGB photo using Depth Anything V2 — no stereo camera or LiDAR required.</p>
<div class="i4j-highlights">
<span class="i4j-pill">Depth Anything V2</span>
<span class="i4j-pill">Single Photo</span>
<span class="i4j-pill">Turbo Colormap</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Depth guide →](use-cases/depth-estimation.md)
[Try live ↗](https://showcase.inference4j.dev/depth-estimation.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var estimator = DepthAnythingEstimator.builder().build()) {
    DepthMap depth = estimator.estimate(Path.of("traffic.jpg"));
}
```

</div>
</div>
</div>
</div>

<!-- ───────── Audio ───────── -->
<div id="i4j-panel-audio" class="i4j-panel" role="tabpanel" aria-labelledby="i4j-tab-audio" data-i4j-panel="audio" hidden markdown="1">
<div class="i4j-slide-nav">
<div class="i4j-dots">
<button type="button" class="i4j-dot is-active" data-i4j-dot>Speech-to-Text</button>
<button type="button" class="i4j-dot" data-i4j-dot>Text-to-Speech</button>
<button type="button" class="i4j-dot" data-i4j-dot>Voice Activity</button>
</div>
<div class="i4j-arrows">
<button type="button" class="i4j-arrow" data-i4j-prev aria-label="Previous slide">&larr;</button>
<span class="i4j-counter" data-i4j-counter>1 / 3</span>
<button type="button" class="i4j-arrow" data-i4j-next aria-label="Next slide">&rarr;</button>
</div>
</div>

<div class="i4j-slide is-active" data-i4j-slide markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Speech-to-Text — Wav2Vec2 + punctuation & casing in 129 ms">
<img src="assets/images/player/audio-stt.webp" alt="Punctuated SpeechRecognizer output compared against raw uppercase Wav2Vec2 output" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Speech-to-Text + Punctuation</h3>
<p>Turn raw uppercase Wav2Vec2 output into clean, punctuated, properly cased sentences in <strong>129 ms</strong> — zero <code>javax.sound</code> needed.</p>
<div class="i4j-highlights">
<span class="i4j-pill">Wav2Vec2</span>
<span class="i4j-pill">129 ms CPU</span>
<span class="i4j-pill">Pure-Java WAV</span>
</div>
<div class="i4j-slide__links" markdown="1">

[Speech-to-Text guide →](use-cases/speech-to-text.md)
[Try live ↗](https://showcase.inference4j.dev/speech-to-text.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (SpeechRecognizer stt = new PunctuatedSpeechRecognizer(
        Wav2Vec2Recognizer.builder().build(),
        PunctCapSegModel.builder().stride(64).build())) {
    String text = stt.transcribe(Path.of("speech.wav")).text();
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Text-to-Speech — Kokoro 82M generating 7.0 s of speech in 0.5 s">
<img src="assets/images/player/audio-tts.webp" alt="Kokoro 82M text-to-speech output showing audio player, phonemes, and 14x realtime synthesis" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Text-to-Speech</h3>
<p>Synthesize natural English speech with Kokoro 82M or Kitten TTS 2 nano — <strong>7 seconds of audio in 0.5 s</strong> on CPU, streamed chunk by chunk.</p>
<div class="i4j-highlights">
<span class="i4j-pill">Kokoro 82M</span>
<span class="i4j-pill">14&times; Realtime</span>
<span class="i4j-pill">Apache-2.0</span>
</div>
<div class="i4j-slide__links" markdown="1">

[TTS guide →](use-cases/text-to-speech.md)
[Try live ↗](https://showcase.inference4j.dev/text-to-speech.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (SpeechSynthesizer tts = KokoroSynthesizer.builder()
        .voice("af_heart").build()) {
    AudioData audio = tts.synthesize("Fast, accurate, private.");
    AudioWriter.write(audio, Path.of("speech.wav"));
}
```

</div>
</div>
</div>

<div class="i4j-slide" data-i4j-slide hidden markdown="1">
<div class="i4j-slide__media">
<button type="button" class="i4j-slide__img-btn" data-caption="Voice Activity Detection — Silero VAD isolating 3 speech segments with exact timestamps">
<img src="assets/images/player/audio-vad.webp" alt="Silero VAD timeline separating speech segments from silence gaps" loading="lazy">
</button>
</div>
<div class="i4j-slide__body" markdown="1">
<div class="i4j-slide__meta" markdown="1">
<h3>Voice Activity Detection</h3>
<p>Segment recordings into speech and silence with a tiny 2.2 MB model before sending clips to transcription or storage.</p>
<div class="i4j-highlights">
<span class="i4j-pill">Silero VAD</span>
<span class="i4j-pill">2.2 MB Model</span>
<span class="i4j-pill">Native Ready</span>
</div>
<div class="i4j-slide__links" markdown="1">

[VAD guide →](use-cases/voice-activity-detection.md)
[Try live ↗](https://showcase.inference4j.dev/voice-activity.html)

</div>
</div>
<div class="i4j-slide__code" markdown="1">

```java
try (var vad = SileroVadDetector.builder().build()) {
    List<VoiceSegment> segments = vad.detect(Path.of("meeting.wav"));
    // [VoiceSegment[start=0.50, end=4.56, confidence=0.99], ...]
}
```

</div>
</div>
</div>
</div>

</div>

<div id="i4j-lightbox" class="i4j-lightbox" hidden role="dialog" aria-modal="true" aria-label="Screenshot preview">
  <button type="button" class="i4j-lightbox__close" aria-label="Close preview">&times;</button>
  <img src="" alt="">
  <div class="i4j-lightbox__caption"></div>
</div>

## Works with your stack

Drop in the integration for the framework you already run — with lazy bean wiring, health checks, metrics, model cache dashboards, and GraalVM / Mandrel Native Image support.

<div class="i4j-stack-grid">
  <a class="i4j-stack-card" href="guides/spring-boot/">
    <strong>Spring Boot 4</strong>
    <span>Auto-configuration starter, Actuator health &amp; models endpoint, Micrometer metrics, and built-in dashboard.</span>
  </a>
  <a class="i4j-stack-card" href="guides/quarkus/">
    <strong>Quarkus &amp; Native</strong>
    <span>Quarkiverse extension on Maven Central with Dev UI, health checks, and sub-second Mandrel native binaries.</span>
  </a>
  <a class="i4j-stack-card" href="guides/micronaut/">
    <strong>Micronaut 4 &amp; Native</strong>
    <span>Lazy singleton beans, warmup, endpoints, and automatic Linux AWT &amp; HarfBuzz FFM native metadata.</span>
  </a>
  <a class="i4j-stack-card" href="guides/langchain4j/">
    <strong>LangChain4j</strong>
    <span>In-process <code>EmbeddingModel</code>, <code>ScoringModel</code>, <code>DecisionModel</code>, PII redaction, guardrails, and OCR/audio parsers.</span>
  </a>
</div>

## Why inference4j?

Running an ML model in Java sounds easy — until you hit preprocessing, tokenization, tensor layouts, decoding, and NMS. `inference4j` encapsulates all of that behind plain Java types and auto-cached ONNX models:

<div class="i4j-benefits">
  <div class="i4j-benefit">
    <strong>No tokenization</strong>
    <span>WordPiece, BPE, and Unigram tokenizers are built in and configured automatically.</span>
  </div>
  <div class="i4j-benefit">
    <strong>No tensor plumbing</strong>
    <span>Pass a <code>String</code>, <code>BufferedImage</code>, or <code>Path</code> — get Java records back.</span>
  </div>
  <div class="i4j-benefit">
    <strong>No model setup</strong>
    <span>Auto-downloaded from Hugging Face and cached locally on first use (offline mode supported).</span>
  </div>
  <div class="i4j-benefit">
    <strong>No Python sidecar</strong>
    <span>Runs directly inside your JVM or native binary via ONNX Runtime.</span>
  </div>
</div>

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '18px'}}}%%
flowchart TD
    Input["<b>Java Object</b><br>String, BufferedImage, Path"]

    subgraph inference4j["inference4j wrapper"]
        Pre["<b>Preprocess</b><br>tokenize text, resize/normalize image, load audio"]
        Infer["<b>Infer</b><br>ONNX Runtime forward pass"]
        Post["<b>Postprocess</b><br>softmax, decode, NMS, label mapping"]
        Pre --> Infer --> Post
    end

    Output["<b>Java Object</b><br>Classification, Transcription, Detection"]

    Input --> Pre
    Post --> Output
```

Learn more about the pipeline architecture in [How It Works](getting-started/how-it-works.md). `inference4j` complements orchestration frameworks like [Spring AI](https://spring.io/projects/spring-ai) and [LangChain4j](https://docs.langchain4j.dev/) — run your guardrails, embeddings, OCR, and decision models locally right next to your LLM chains.

<div class="i4j-final-cta" markdown="1">

**Ready to run your first model in 30 seconds?**

<div class="i4j-hero__actions" markdown="1">

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Try Live Showcase ↗](https://showcase.inference4j.dev/){ .md-button }
[Browse use cases](use-cases/sentiment-analysis.md){ .md-button }

</div>
</div>
