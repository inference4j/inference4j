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
package io.github.inference4j.micronaut;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import io.github.inference4j.micronaut.Inference4jProperties.GlinerPreset;
import io.github.inference4j.micronaut.Inference4jProperties.ObjectDetectorArchitecture;
import io.github.inference4j.micronaut.Inference4jProperties.SearchRerankerModel;
import io.github.inference4j.micronaut.Inference4jProperties.SpeechSynthesizerModel;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class Inference4jPropertiesTest {

    @Test
    void defaultsMatchSpringBootStarterAndQuarkus() {
        String prevCacheDir = System.clearProperty("inference4j.cache.dir");
        String prevOffline = System.clearProperty("inference4j.offline");
        try (ApplicationContext ctx = ApplicationContext.builder()
                .environmentPropertySource(false)
                .start()) {
            Inference4jProperties props = ctx.getBean(Inference4jProperties.class);

            assertThat(props.getCacheDir()).isNull();
            assertThat(props.getOffline()).isNull();
            assertThat(props.getNativeLibraryPath()).isNull();
            assertThat(props.isWarmup()).isFalse();

            assertThat(props.getNlp().getTextClassifier().isEnabled()).isFalse();
            assertThat(props.getNlp().getTextClassifier().getModelId())
                    .isEqualTo("inference4j/distilbert-base-uncased-finetuned-sst-2-english");
            assertThat(props.getNlp().getTextEmbedder().getModelId()).isNull();
            assertThat(props.getNlp().getSearchReranker().getModel()).isEqualTo(SearchRerankerModel.MINILM);
            assertThat(props.getNlp().getSearchReranker().getModelId())
                    .isEqualTo("inference4j/ms-marco-MiniLM-L-6-v2");
            assertThat(props.getNlp().getNamedEntityRecognizer().getModelId())
                    .isEqualTo("inference4j/distilbert-NER");
            assertThat(props.getNlp().getPromptInjectionDetector().isEnabled()).isFalse();
            assertThat(props.getNlp().getZeroShotEntityRecognizer().getPreset()).isEqualTo(GlinerPreset.PII);
            assertThat(props.getNlp().getDecisionModel().isEnabled()).isFalse();
            assertThat(props.getNlp().getDecisionModel().getModelId()).isEqualTo("inference4j/gliclass-v4-edge");
            assertThat(props.getNlp().getDecisionModel().getMaxLength()).isNull();
            assertThat(props.getNlp().getDecisionModel().getYesNoThreshold()).isNull();

            assertThat(props.getVision().getImageClassifier().getModelId()).isEqualTo("inference4j/resnet50-v1-7");
            assertThat(props.getVision().getObjectDetector().getArchitecture())
                    .isEqualTo(ObjectDetectorArchitecture.DETR);
            assertThat(props.getVision().getObjectDetector().getModelId()).isEqualTo("inference4j/dfine-small-coco");
            assertThat(props.getVision().getPoseDetector().getModelId()).isEqualTo("inference4j/rtmo-s-coco");
            assertThat(props.getVision().getPoseDetector().getConfidenceThreshold()).isNull();
            assertThat(props.getVision().getTextDetector().getModelId()).isEqualTo("inference4j/craft-mlt-25k");

            assertThat(props.getAudio().getSpeechRecognizer().getModelId())
                    .isEqualTo("inference4j/wav2vec2-base-960h");
            assertThat(props.getAudio().getVad().getModelId()).isEqualTo("inference4j/silero-vad");
            assertThat(props.getAudio().getSpeechSynthesizer().getModel()).isEqualTo(SpeechSynthesizerModel.KITTEN);
            assertThat(props.getAudio().getSpeechSynthesizer().getModelId())
                    .isEqualTo("inference4j/kitten-tts-2-nano-en");

            assertThat(props.getGenai().getTextGenerator().getModel()).isEqualTo("phi-3-mini");
            assertThat(props.getGenai().getVisionLanguage().getModel()).isEqualTo("phi-3.5-vision");
            assertThat(props.getGenai().getWhisper().getModelId()).isEqualTo("inference4j/whisper-small-genai");
            assertThat(props.getGenai().getWhisper().getLanguage()).isEqualTo("en");
            assertThat(props.getGenai().getWhisper().getTask()).isEqualTo("transcribe");
        } finally {
            if (prevCacheDir != null) {
                System.setProperty("inference4j.cache.dir", prevCacheDir);
            }
            if (prevOffline != null) {
                System.setProperty("inference4j.offline", prevOffline);
            }
        }
    }

    @Test
    void bindsNestedPropertiesAndResolvesModelDefaults() {
        Map<String, Object> config = Map.ofEntries(
                Map.entry("inference4j.cache-dir", "/tmp/i4j-cache"),
                Map.entry("inference4j.offline", true),
                Map.entry("inference4j.warmup", true),
                Map.entry("inference4j.nlp.search-reranker.model", "bge"),
                Map.entry("inference4j.nlp.prompt-injection-detector.injection-label", "INJECTION"),
                Map.entry("inference4j.nlp.prompt-injection-detector.threshold", 0.75f),
                Map.entry("inference4j.nlp.prompt-injection-detector.max-length", 256),
                Map.entry("inference4j.nlp.prompt-injection-detector.stride", 64),
                Map.entry("inference4j.nlp.zero-shot-entity-recognizer.preset", "small"),
                Map.entry("inference4j.nlp.zero-shot-entity-recognizer.labels", List.of("person", "org")),
                Map.entry("inference4j.nlp.zero-shot-entity-recognizer.multi-label", true),
                Map.entry("inference4j.nlp.decision-model.enabled", true),
                Map.entry("inference4j.nlp.decision-model.warmup", false),
                Map.entry("inference4j.nlp.decision-model.model-id", "acme/custom-decision"),
                Map.entry("inference4j.nlp.decision-model.max-length", 1024),
                Map.entry("inference4j.nlp.decision-model.yes-no-threshold", 0.7f),
                Map.entry("inference4j.nlp.text-classifier.warmup", false),
                Map.entry("inference4j.vision.object-detector.architecture", "yolov8"),
                Map.entry("inference4j.vision.pose-detector.confidence-threshold", 0.8f),
                Map.entry("inference4j.audio.speech-synthesizer.model", "kokoro"),
                Map.entry("inference4j.audio.speech-synthesizer.voice", "af_heart"),
                Map.entry("inference4j.audio.speech-synthesizer.speed", 1.25f),
                Map.entry("inference4j.audio.speech-synthesizer.max-chunk-phonemes", 120),
                Map.entry("inference4j.genai.text-generator.model", "qwen3-0.6b"),
                Map.entry("inference4j.genai.text-generator.max-new-tokens", 64),
                Map.entry("inference4j.genai.text-generator.repetition-penalty", 1.1),
                Map.entry("inference4j.genai.whisper.language", "pt"),
                Map.entry("inference4j.genai.whisper.task", "translate"),
                Map.entry("inference4j.genai.whisper.intra-op-threads", 4));

        try (ApplicationContext ctx = ApplicationContext.run(config)) {
            Inference4jProperties props = ctx.getBean(Inference4jProperties.class);

            assertThat(props.getCacheDir()).isEqualTo(Path.of("/tmp/i4j-cache"));
            assertThat(props.getOffline()).isTrue();
            assertThat(props.isWarmup()).isTrue();
            assertThat(props.shouldWarmup(props.getNlp().getTextClassifier())).isFalse();
            assertThat(props.shouldWarmup(props.getNlp().getSearchReranker())).isTrue();

            assertThat(props.getNlp().getSearchReranker().getModel()).isEqualTo(SearchRerankerModel.BGE);
            assertThat(props.getNlp().getSearchReranker().getModelId()).isEqualTo("inference4j/bge-reranker-v2-m3");
            assertThat(props.getNlp().getPromptInjectionDetector().getInjectionLabel()).isEqualTo("INJECTION");
            assertThat(props.getNlp().getPromptInjectionDetector().getThreshold()).isEqualTo(0.75f);
            assertThat(props.getNlp().getPromptInjectionDetector().getMaxLength()).isEqualTo(256);
            assertThat(props.getNlp().getPromptInjectionDetector().getStride()).isEqualTo(64);
            assertThat(props.getNlp().getZeroShotEntityRecognizer().getPreset()).isEqualTo(GlinerPreset.SMALL);
            assertThat(props.getNlp().getZeroShotEntityRecognizer().getLabels()).containsExactly("person", "org");
            assertThat(props.getNlp().getZeroShotEntityRecognizer().getMultiLabel()).isTrue();
            assertThat(props.getNlp().getDecisionModel().isEnabled()).isTrue();
            assertThat(props.getNlp().getDecisionModel().getModelId()).isEqualTo("acme/custom-decision");
            assertThat(props.getNlp().getDecisionModel().getMaxLength()).isEqualTo(1024);
            assertThat(props.getNlp().getDecisionModel().getYesNoThreshold()).isEqualTo(0.7f);

            assertThat(props.getVision().getObjectDetector().getArchitecture())
                    .isEqualTo(ObjectDetectorArchitecture.YOLOV8);
            assertThat(props.getVision().getObjectDetector().getModelId()).isEqualTo("inference4j/yolov8n");
            assertThat(props.getVision().getPoseDetector().getConfidenceThreshold()).isEqualTo(0.8f);

            assertThat(props.getAudio().getSpeechSynthesizer().getModel()).isEqualTo(SpeechSynthesizerModel.KOKORO);
            assertThat(props.getAudio().getSpeechSynthesizer().getModelId()).isEqualTo("inference4j/kokoro-82m-v1.0");
            assertThat(props.getAudio().getSpeechSynthesizer().getVoice()).isEqualTo("af_heart");
            assertThat(props.getAudio().getSpeechSynthesizer().getSpeed()).isEqualTo(1.25f);
            assertThat(props.getAudio().getSpeechSynthesizer().getMaxChunkPhonemes()).isEqualTo(120);

            assertThat(props.getGenai().getTextGenerator().getModel()).isEqualTo("qwen3-0.6b");
            assertThat(props.getGenai().getTextGenerator().getMaxNewTokens()).isEqualTo(64);
            assertThat(props.getGenai().getTextGenerator().getRepetitionPenalty()).isEqualTo(1.1);
            assertThat(props.getGenai().getWhisper().getLanguage()).isEqualTo("pt");
            assertThat(props.getGenai().getWhisper().getTask()).isEqualTo("translate");
            assertThat(props.getGenai().getWhisper().getIntraOpThreads()).isEqualTo(4);
        }
    }
}
