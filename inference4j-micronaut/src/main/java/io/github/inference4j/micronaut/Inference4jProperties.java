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
import java.time.Duration;
import java.util.List;
import java.util.Map;

import io.micronaut.context.annotation.ConfigurationProperties;
import io.micronaut.core.annotation.Nullable;

/**
 * Configuration properties for inference4j tasks in Micronaut.
 *
 * <p>Each task is opt-in: set {@code inference4j.<domain>.<task>.enabled=true}
 * in your application configuration to create the corresponding bean.
 */
@ConfigurationProperties("inference4j")
public class Inference4jProperties {

    @Nullable
    private Path cacheDir;

    @Nullable
    private Boolean offline;

    @Nullable
    private Path nativeLibraryPath;

    private boolean warmup = false;

    private final NlpProperties nlp;

    private final VisionProperties vision;

    private final AudioProperties audio;

    private final GenaiProperties genai;

    private final MetricsProperties metrics;

    private final HealthProperties health;

    private final EndpointsProperties endpoints;

    private final DashboardProperties dashboard;

    private final LangChain4jProperties langchain4j;

    public Inference4jProperties(
            NlpProperties nlp,
            VisionProperties vision,
            AudioProperties audio,
            GenaiProperties genai,
            MetricsProperties metrics,
            HealthProperties health,
            EndpointsProperties endpoints,
            DashboardProperties dashboard,
            LangChain4jProperties langchain4j) {
        this.nlp = nlp;
        this.vision = vision;
        this.audio = audio;
        this.genai = genai;
        this.metrics = metrics;
        this.health = health;
        this.endpoints = endpoints;
        this.dashboard = dashboard;
        this.langchain4j = langchain4j;
    }

    @Nullable
    public Path getCacheDir() {
        return cacheDir;
    }

    public void setCacheDir(@Nullable Path cacheDir) {
        this.cacheDir = cacheDir;
    }

    @Nullable
    public Boolean getOffline() {
        return offline;
    }

    public void setOffline(@Nullable Boolean offline) {
        this.offline = offline;
    }

    @Nullable
    public Path getNativeLibraryPath() {
        return nativeLibraryPath;
    }

    public void setNativeLibraryPath(@Nullable Path nativeLibraryPath) {
        this.nativeLibraryPath = nativeLibraryPath;
    }

    public boolean isWarmup() {
        return warmup;
    }

    public void setWarmup(boolean warmup) {
        this.warmup = warmup;
    }

    public NlpProperties getNlp() {
        return nlp;
    }

    public VisionProperties getVision() {
        return vision;
    }

    public AudioProperties getAudio() {
        return audio;
    }

    public GenaiProperties getGenai() {
        return genai;
    }

    public MetricsProperties getMetrics() {
        return metrics;
    }

    public HealthProperties getHealth() {
        return health;
    }

    public EndpointsProperties getEndpoints() {
        return endpoints;
    }

    public DashboardProperties getDashboard() {
        return dashboard;
    }

    public LangChain4jProperties getLangchain4j() {
        return langchain4j;
    }

    /**
     * Returns whether the given task should be warmed up eagerly on {@code StartupEvent}.
     */
    public boolean shouldWarmup(TaskProperties task) {
        return task.getWarmup() != null ? task.getWarmup() : warmup;
    }

    /**
     * Base properties shared by task configurations. Intentionally unannotated so each subclass defines its own
     * {@link ConfigurationProperties} prefix.
     */
    public static class TaskProperties {

        private boolean enabled = false;

        @Nullable
        private String modelId;

        @Nullable
        private Boolean warmup;

        public TaskProperties() {
        }

        public TaskProperties(@Nullable String defaultModelId) {
            this.modelId = defaultModelId;
        }

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        @Nullable
        public String getModelId() {
            return modelId;
        }

        public void setModelId(@Nullable String modelId) {
            this.modelId = modelId;
        }

        @Nullable
        public Boolean getWarmup() {
            return warmup;
        }

        public void setWarmup(@Nullable Boolean warmup) {
            this.warmup = warmup;
        }
    }

    @ConfigurationProperties("nlp")
    public static class NlpProperties {

        private final TextClassifierProperties textClassifier;
        private final TextEmbedderProperties textEmbedder;
        private final SearchRerankerProperties searchReranker;
        private final NamedEntityRecognizerProperties namedEntityRecognizer;
        private final PromptInjectionDetectorProperties promptInjectionDetector;
        private final ZeroShotEntityRecognizerProperties zeroShotEntityRecognizer;
        private final DecisionModelProperties decisionModel;

        public NlpProperties(
                TextClassifierProperties textClassifier,
                TextEmbedderProperties textEmbedder,
                SearchRerankerProperties searchReranker,
                NamedEntityRecognizerProperties namedEntityRecognizer,
                PromptInjectionDetectorProperties promptInjectionDetector,
                ZeroShotEntityRecognizerProperties zeroShotEntityRecognizer,
                DecisionModelProperties decisionModel) {
            this.textClassifier = textClassifier;
            this.textEmbedder = textEmbedder;
            this.searchReranker = searchReranker;
            this.namedEntityRecognizer = namedEntityRecognizer;
            this.promptInjectionDetector = promptInjectionDetector;
            this.zeroShotEntityRecognizer = zeroShotEntityRecognizer;
            this.decisionModel = decisionModel;
        }

        public TextClassifierProperties getTextClassifier() {
            return textClassifier;
        }

        public TextEmbedderProperties getTextEmbedder() {
            return textEmbedder;
        }

        public SearchRerankerProperties getSearchReranker() {
            return searchReranker;
        }

        public NamedEntityRecognizerProperties getNamedEntityRecognizer() {
            return namedEntityRecognizer;
        }

        public PromptInjectionDetectorProperties getPromptInjectionDetector() {
            return promptInjectionDetector;
        }

        public ZeroShotEntityRecognizerProperties getZeroShotEntityRecognizer() {
            return zeroShotEntityRecognizer;
        }

        public DecisionModelProperties getDecisionModel() {
            return decisionModel;
        }
    }

    @ConfigurationProperties("nlp.decision-model")
    public static class DecisionModelProperties extends TaskProperties {

        @Nullable
        private Integer maxLength;

        @Nullable
        private Float yesNoThreshold;

        public DecisionModelProperties() {
            super("inference4j/gliclass-v4-edge");
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Float getYesNoThreshold() {
            return yesNoThreshold;
        }

        public void setYesNoThreshold(@Nullable Float yesNoThreshold) {
            this.yesNoThreshold = yesNoThreshold;
        }
    }

    @ConfigurationProperties("nlp.text-classifier")
    public static class TextClassifierProperties extends TaskProperties {

        public TextClassifierProperties() {
            super("inference4j/distilbert-base-uncased-finetuned-sst-2-english");
        }
    }

    @ConfigurationProperties("nlp.text-embedder")
    public static class TextEmbedderProperties extends TaskProperties {

        public TextEmbedderProperties() {
            super(null);
        }
    }

    @ConfigurationProperties("nlp.search-reranker")
    public static class SearchRerankerProperties extends TaskProperties {

        private SearchRerankerModel model = SearchRerankerModel.MINILM;

        public SearchRerankerModel getModel() {
            return model;
        }

        public void setModel(SearchRerankerModel model) {
            this.model = model;
        }

        @Override
        public String getModelId() {
            String configured = super.getModelId();
            if (configured != null && !configured.isBlank()) {
                return configured;
            }
            return model.getDefaultModelId();
        }
    }

    public enum SearchRerankerModel {

        /** ms-marco-MiniLM-L-6-v2 through {@code MiniLMSearchReranker}: 91 MB, English (Apache-2.0). */
        MINILM("inference4j/ms-marco-MiniLM-L-6-v2"),

        /** bge-reranker-v2-m3 through {@code BgeSearchReranker}: int8, 571 MB, multilingual (Apache-2.0). */
        BGE("inference4j/bge-reranker-v2-m3");

        private final String defaultModelId;

        SearchRerankerModel(String defaultModelId) {
            this.defaultModelId = defaultModelId;
        }

        public String getDefaultModelId() {
            return defaultModelId;
        }
    }

    @ConfigurationProperties("nlp.named-entity-recognizer")
    public static class NamedEntityRecognizerProperties extends TaskProperties {

        public NamedEntityRecognizerProperties() {
            super("inference4j/distilbert-NER");
        }
    }

    @ConfigurationProperties("nlp.prompt-injection-detector")
    public static class PromptInjectionDetectorProperties extends TaskProperties {

        @Nullable
        private String injectionLabel;

        @Nullable
        private Float threshold;

        @Nullable
        private Integer maxLength;

        @Nullable
        private Integer stride;

        @Nullable
        public String getInjectionLabel() {
            return injectionLabel;
        }

        public void setInjectionLabel(@Nullable String injectionLabel) {
            this.injectionLabel = injectionLabel;
        }

        @Nullable
        public Float getThreshold() {
            return threshold;
        }

        public void setThreshold(@Nullable Float threshold) {
            this.threshold = threshold;
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Integer getStride() {
            return stride;
        }

        public void setStride(@Nullable Integer stride) {
            this.stride = stride;
        }
    }

    @ConfigurationProperties("nlp.zero-shot-entity-recognizer")
    public static class ZeroShotEntityRecognizerProperties extends TaskProperties {

        private GlinerPreset preset = GlinerPreset.PII;

        @Nullable
        private List<String> labels;

        @Nullable
        private Float threshold;

        @Nullable
        private Boolean multiLabel;

        @Nullable
        private Integer stride;

        public GlinerPreset getPreset() {
            return preset;
        }

        public void setPreset(GlinerPreset preset) {
            this.preset = preset;
        }

        @Nullable
        public List<String> getLabels() {
            return labels;
        }

        public void setLabels(@Nullable List<String> labels) {
            this.labels = labels;
        }

        @Nullable
        public Float getThreshold() {
            return threshold;
        }

        public void setThreshold(@Nullable Float threshold) {
            this.threshold = threshold;
        }

        @Nullable
        public Boolean getMultiLabel() {
            return multiLabel;
        }

        public void setMultiLabel(@Nullable Boolean multiLabel) {
            this.multiLabel = multiLabel;
        }

        @Nullable
        public Integer getStride() {
            return stride;
        }

        public void setStride(@Nullable Integer stride) {
            this.stride = stride;
        }
    }

    public enum GlinerPreset {
        PII,
        SMALL
    }

    @ConfigurationProperties("vision")
    public static class VisionProperties {

        private final ImageClassifierProperties imageClassifier;
        private final ObjectDetectorProperties objectDetector;
        private final PoseDetectorProperties poseDetector;
        private final TextDetectorProperties textDetector;

        public VisionProperties(
                ImageClassifierProperties imageClassifier,
                ObjectDetectorProperties objectDetector,
                PoseDetectorProperties poseDetector,
                TextDetectorProperties textDetector) {
            this.imageClassifier = imageClassifier;
            this.objectDetector = objectDetector;
            this.poseDetector = poseDetector;
            this.textDetector = textDetector;
        }

        public ImageClassifierProperties getImageClassifier() {
            return imageClassifier;
        }

        public ObjectDetectorProperties getObjectDetector() {
            return objectDetector;
        }

        public PoseDetectorProperties getPoseDetector() {
            return poseDetector;
        }

        public TextDetectorProperties getTextDetector() {
            return textDetector;
        }
    }

    @ConfigurationProperties("vision.image-classifier")
    public static class ImageClassifierProperties extends TaskProperties {

        public ImageClassifierProperties() {
            super("inference4j/resnet50-v1-7");
        }
    }

    @ConfigurationProperties("vision.object-detector")
    public static class ObjectDetectorProperties extends TaskProperties {

        private ObjectDetectorArchitecture architecture = ObjectDetectorArchitecture.DETR;

        public ObjectDetectorArchitecture getArchitecture() {
            return architecture;
        }

        public void setArchitecture(ObjectDetectorArchitecture architecture) {
            this.architecture = architecture;
        }

        @Override
        public String getModelId() {
            String configured = super.getModelId();
            if (configured != null && !configured.isBlank()) {
                return configured;
            }
            return architecture.getDefaultModelId();
        }
    }

    public enum ObjectDetectorArchitecture {

        /** DETR-family models through {@code DetrDetector}, such as D-FINE and RT-DETRv2 (Apache-2.0). */
        DETR("inference4j/dfine-small-coco"),

        /** YOLOv8 models through {@code YoloV8Detector} (AGPL-3.0 weights). */
        YOLOV8("inference4j/yolov8n"),

        /** YOLO26 models through {@code Yolo26Detector} (AGPL-3.0 weights). */
        YOLO26("inference4j/yolo26n");

        private final String defaultModelId;

        ObjectDetectorArchitecture(String defaultModelId) {
            this.defaultModelId = defaultModelId;
        }

        public String getDefaultModelId() {
            return defaultModelId;
        }
    }

    @ConfigurationProperties("vision.pose-detector")
    public static class PoseDetectorProperties extends TaskProperties {

        @Nullable
        private Float confidenceThreshold;

        public PoseDetectorProperties() {
            super("inference4j/rtmo-s-coco");
        }

        @Nullable
        public Float getConfidenceThreshold() {
            return confidenceThreshold;
        }

        public void setConfidenceThreshold(@Nullable Float confidenceThreshold) {
            this.confidenceThreshold = confidenceThreshold;
        }
    }

    @ConfigurationProperties("vision.text-detector")
    public static class TextDetectorProperties extends TaskProperties {

        public TextDetectorProperties() {
            super("inference4j/craft-mlt-25k");
        }
    }

    @ConfigurationProperties("audio")
    public static class AudioProperties {

        private final SpeechRecognizerProperties speechRecognizer;
        private final VadProperties vad;
        private final SpeechSynthesizerProperties speechSynthesizer;

        public AudioProperties(
                SpeechRecognizerProperties speechRecognizer,
                VadProperties vad,
                SpeechSynthesizerProperties speechSynthesizer) {
            this.speechRecognizer = speechRecognizer;
            this.vad = vad;
            this.speechSynthesizer = speechSynthesizer;
        }

        public SpeechRecognizerProperties getSpeechRecognizer() {
            return speechRecognizer;
        }

        public VadProperties getVad() {
            return vad;
        }

        public SpeechSynthesizerProperties getSpeechSynthesizer() {
            return speechSynthesizer;
        }
    }

    @ConfigurationProperties("audio.speech-recognizer")
    public static class SpeechRecognizerProperties extends TaskProperties {

        public SpeechRecognizerProperties() {
            super("inference4j/wav2vec2-base-960h");
        }
    }

    @ConfigurationProperties("audio.vad")
    public static class VadProperties extends TaskProperties {

        public VadProperties() {
            super("inference4j/silero-vad");
        }
    }

    @ConfigurationProperties("audio.speech-synthesizer")
    public static class SpeechSynthesizerProperties extends TaskProperties {

        private SpeechSynthesizerModel model = SpeechSynthesizerModel.KITTEN;

        @Nullable
        private String voice;

        @Nullable
        private Float speed;

        @Nullable
        private Integer maxChunkPhonemes;

        public SpeechSynthesizerModel getModel() {
            return model;
        }

        public void setModel(SpeechSynthesizerModel model) {
            this.model = model;
        }

        @Nullable
        public String getVoice() {
            return voice;
        }

        public void setVoice(@Nullable String voice) {
            this.voice = voice;
        }

        @Nullable
        public Float getSpeed() {
            return speed;
        }

        public void setSpeed(@Nullable Float speed) {
            this.speed = speed;
        }

        @Nullable
        public Integer getMaxChunkPhonemes() {
            return maxChunkPhonemes;
        }

        public void setMaxChunkPhonemes(@Nullable Integer maxChunkPhonemes) {
            this.maxChunkPhonemes = maxChunkPhonemes;
        }

        @Override
        public String getModelId() {
            String configured = super.getModelId();
            if (configured != null && !configured.isBlank()) {
                return configured;
            }
            return model.getDefaultModelId();
        }
    }

    public enum SpeechSynthesizerModel {

        /** Kitten TTS 2 through {@code KittenSynthesizer}: nano, 17 MB, 10 voices (Apache-2.0). */
        KITTEN("inference4j/kitten-tts-2-nano-en"),

        /** Kokoro 82M v1.0 through {@code KokoroSynthesizer}: 92 MB, 28 voices (Apache-2.0). */
        KOKORO("inference4j/kokoro-82m-v1.0");

        private final String defaultModelId;

        SpeechSynthesizerModel(String defaultModelId) {
            this.defaultModelId = defaultModelId;
        }

        public String getDefaultModelId() {
            return defaultModelId;
        }
    }

    @ConfigurationProperties("genai")
    public static class GenaiProperties {

        private final TextGeneratorProperties textGenerator;
        private final VisionLanguageProperties visionLanguage;
        private final WhisperProperties whisper;

        public GenaiProperties(
                TextGeneratorProperties textGenerator,
                VisionLanguageProperties visionLanguage,
                WhisperProperties whisper) {
            this.textGenerator = textGenerator;
            this.visionLanguage = visionLanguage;
            this.whisper = whisper;
        }

        public TextGeneratorProperties getTextGenerator() {
            return textGenerator;
        }

        public VisionLanguageProperties getVisionLanguage() {
            return visionLanguage;
        }

        public WhisperProperties getWhisper() {
            return whisper;
        }
    }

    @ConfigurationProperties("genai.text-generator")
    public static class TextGeneratorProperties extends TaskProperties {

        private String model = "phi-3-mini";

        @Nullable
        private Integer maxLength;

        @Nullable
        private Integer maxNewTokens;

        @Nullable
        private Double temperature;

        @Nullable
        private Integer topK;

        @Nullable
        private Double topP;

        @Nullable
        private Double repetitionPenalty;

        @Nullable
        private Integer intraOpThreads;

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Integer getMaxNewTokens() {
            return maxNewTokens;
        }

        public void setMaxNewTokens(@Nullable Integer maxNewTokens) {
            this.maxNewTokens = maxNewTokens;
        }

        @Nullable
        public Double getTemperature() {
            return temperature;
        }

        public void setTemperature(@Nullable Double temperature) {
            this.temperature = temperature;
        }

        @Nullable
        public Integer getTopK() {
            return topK;
        }

        public void setTopK(@Nullable Integer topK) {
            this.topK = topK;
        }

        @Nullable
        public Double getTopP() {
            return topP;
        }

        public void setTopP(@Nullable Double topP) {
            this.topP = topP;
        }

        @Nullable
        public Double getRepetitionPenalty() {
            return repetitionPenalty;
        }

        public void setRepetitionPenalty(@Nullable Double repetitionPenalty) {
            this.repetitionPenalty = repetitionPenalty;
        }

        @Nullable
        public Integer getIntraOpThreads() {
            return intraOpThreads;
        }

        public void setIntraOpThreads(@Nullable Integer intraOpThreads) {
            this.intraOpThreads = intraOpThreads;
        }
    }

    @ConfigurationProperties("genai.vision-language")
    public static class VisionLanguageProperties extends TaskProperties {

        private String model = "phi-3.5-vision";

        @Nullable
        private Integer maxLength;

        @Nullable
        private Double temperature;

        @Nullable
        private Integer topK;

        @Nullable
        private Double topP;

        @Nullable
        private Integer intraOpThreads;

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Double getTemperature() {
            return temperature;
        }

        public void setTemperature(@Nullable Double temperature) {
            this.temperature = temperature;
        }

        @Nullable
        public Integer getTopK() {
            return topK;
        }

        public void setTopK(@Nullable Integer topK) {
            this.topK = topK;
        }

        @Nullable
        public Double getTopP() {
            return topP;
        }

        public void setTopP(@Nullable Double topP) {
            this.topP = topP;
        }

        @Nullable
        public Integer getIntraOpThreads() {
            return intraOpThreads;
        }

        public void setIntraOpThreads(@Nullable Integer intraOpThreads) {
            this.intraOpThreads = intraOpThreads;
        }
    }

    @ConfigurationProperties("genai.whisper")
    public static class WhisperProperties extends TaskProperties {

        private String language = "en";

        private String task = "transcribe";

        @Nullable
        private Integer maxLength;

        @Nullable
        private Double temperature;

        @Nullable
        private Integer topK;

        @Nullable
        private Double topP;

        @Nullable
        private Integer intraOpThreads;

        public WhisperProperties() {
            super("inference4j/whisper-small-genai");
        }

        public String getLanguage() {
            return language;
        }

        public void setLanguage(String language) {
            this.language = language;
        }

        public String getTask() {
            return task;
        }

        public void setTask(String task) {
            this.task = task;
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Double getTemperature() {
            return temperature;
        }

        public void setTemperature(@Nullable Double temperature) {
            this.temperature = temperature;
        }

        @Nullable
        public Integer getTopK() {
            return topK;
        }

        public void setTopK(@Nullable Integer topK) {
            this.topK = topK;
        }

        @Nullable
        public Double getTopP() {
            return topP;
        }

        public void setTopP(@Nullable Double topP) {
            this.topP = topP;
        }

        @Nullable
        public Integer getIntraOpThreads() {
            return intraOpThreads;
        }

        public void setIntraOpThreads(@Nullable Integer intraOpThreads) {
            this.intraOpThreads = intraOpThreads;
        }
    }

    @ConfigurationProperties("metrics")
    public static class MetricsProperties {

        private boolean enabled = true;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }
    }

    @ConfigurationProperties("health")
    public static class HealthProperties {

        private boolean enabled = true;

        private Duration modelCacheTtl = Duration.ofSeconds(10);

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public Duration getModelCacheTtl() {
            return modelCacheTtl;
        }

        public void setModelCacheTtl(Duration modelCacheTtl) {
            this.modelCacheTtl = modelCacheTtl;
        }
    }

    @ConfigurationProperties("endpoints")
    public static class EndpointsProperties {

        private final ModelsEndpointProperties models;

        public EndpointsProperties(ModelsEndpointProperties models) {
            this.models = models;
        }

        public ModelsEndpointProperties getModels() {
            return models;
        }
    }

    @ConfigurationProperties("endpoints.models")
    public static class ModelsEndpointProperties {

        private boolean enabled = true;

        private boolean readOnly = true;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public boolean isReadOnly() {
            return readOnly;
        }

        public void setReadOnly(boolean readOnly) {
            this.readOnly = readOnly;
        }
    }

    @ConfigurationProperties("dashboard")
    public static class DashboardProperties {

        private boolean enabled = false;

        private String path = "/inference4j";

        private boolean readOnly = true;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public String getPath() {
            return path;
        }

        public void setPath(String path) {
            this.path = path;
        }

        public boolean isReadOnly() {
            return readOnly;
        }

        public void setReadOnly(boolean readOnly) {
            this.readOnly = readOnly;
        }
    }

    @ConfigurationProperties("langchain4j")
    public static class LangChain4jProperties {

        private final EmbeddingModelProperties embeddingModel;
        private final ScoringModelProperties scoringModel;
        private final PromptInjectionGuardrailProperties promptInjectionGuardrail;
        private final PiiRedactorProperties piiRedactor;
        private final OcrDocumentParserProperties ocrDocumentParser;
        private final AudioDocumentParserProperties audioDocumentParser;
        private final ChatModelProperties chatModel;

        public LangChain4jProperties(
                EmbeddingModelProperties embeddingModel,
                ScoringModelProperties scoringModel,
                PromptInjectionGuardrailProperties promptInjectionGuardrail,
                PiiRedactorProperties piiRedactor,
                OcrDocumentParserProperties ocrDocumentParser,
                AudioDocumentParserProperties audioDocumentParser,
                ChatModelProperties chatModel) {
            this.embeddingModel = embeddingModel;
            this.scoringModel = scoringModel;
            this.promptInjectionGuardrail = promptInjectionGuardrail;
            this.piiRedactor = piiRedactor;
            this.ocrDocumentParser = ocrDocumentParser;
            this.audioDocumentParser = audioDocumentParser;
            this.chatModel = chatModel;
        }

        public EmbeddingModelProperties getEmbeddingModel() {
            return embeddingModel;
        }

        public ScoringModelProperties getScoringModel() {
            return scoringModel;
        }

        public PromptInjectionGuardrailProperties getPromptInjectionGuardrail() {
            return promptInjectionGuardrail;
        }

        public PiiRedactorProperties getPiiRedactor() {
            return piiRedactor;
        }

        public OcrDocumentParserProperties getOcrDocumentParser() {
            return ocrDocumentParser;
        }

        public AudioDocumentParserProperties getAudioDocumentParser() {
            return audioDocumentParser;
        }

        public ChatModelProperties getChatModel() {
            return chatModel;
        }
    }

    @ConfigurationProperties("langchain4j.embedding-model")
    public static class EmbeddingModelProperties {

        private boolean enabled = false;

        @Nullable
        private String modelId;

        private boolean normalize = true;

        @Nullable
        private Integer dimensions;

        @Nullable
        private Integer maxLength;

        @Nullable
        private Integer stride;

        @Nullable
        private String queryPrefix;

        @Nullable
        private String documentPrefix;

        private String defaultInputType = "document";

        @Nullable
        private Integer dimension;

        @Nullable
        private String responseModelName;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        @Nullable
        public String getModelId() {
            return modelId;
        }

        public void setModelId(@Nullable String modelId) {
            this.modelId = modelId;
        }

        public boolean isNormalize() {
            return normalize;
        }

        public void setNormalize(boolean normalize) {
            this.normalize = normalize;
        }

        @Nullable
        public Integer getDimensions() {
            return dimensions;
        }

        public void setDimensions(@Nullable Integer dimensions) {
            this.dimensions = dimensions;
        }

        @Nullable
        public Integer getMaxLength() {
            return maxLength;
        }

        public void setMaxLength(@Nullable Integer maxLength) {
            this.maxLength = maxLength;
        }

        @Nullable
        public Integer getStride() {
            return stride;
        }

        public void setStride(@Nullable Integer stride) {
            this.stride = stride;
        }

        @Nullable
        public String getQueryPrefix() {
            return queryPrefix;
        }

        public void setQueryPrefix(@Nullable String queryPrefix) {
            this.queryPrefix = queryPrefix;
        }

        @Nullable
        public String getDocumentPrefix() {
            return documentPrefix;
        }

        public void setDocumentPrefix(@Nullable String documentPrefix) {
            this.documentPrefix = documentPrefix;
        }

        public String getDefaultInputType() {
            return defaultInputType;
        }

        public void setDefaultInputType(String defaultInputType) {
            this.defaultInputType = defaultInputType;
        }

        @Nullable
        public Integer getDimension() {
            return dimension;
        }

        public void setDimension(@Nullable Integer dimension) {
            this.dimension = dimension;
        }

        @Nullable
        public String getResponseModelName() {
            return responseModelName;
        }

        public void setResponseModelName(@Nullable String responseModelName) {
            this.responseModelName = responseModelName;
        }
    }

    @ConfigurationProperties("langchain4j.scoring-model")
    public static class ScoringModelProperties {

        private boolean enabled = false;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }
    }

    @ConfigurationProperties("langchain4j.prompt-injection-guardrail")
    public static class PromptInjectionGuardrailProperties {

        private boolean enabled = false;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }
    }

    @ConfigurationProperties("langchain4j.pii-redactor")
    public static class PiiRedactorProperties {

        private boolean enabled = false;

        private PiiSource source = PiiSource.ZERO_SHOT;

        @Nullable
        private List<String> labels;

        @Nullable
        private Float minScore;

        private Map<String, Float> labelMinScores = Map.of();

        @Nullable
        private List<String> keepPatterns;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public PiiSource getSource() {
            return source;
        }

        public void setSource(PiiSource source) {
            this.source = source;
        }

        @Nullable
        public List<String> getLabels() {
            return labels;
        }

        public void setLabels(@Nullable List<String> labels) {
            this.labels = labels;
        }

        @Nullable
        public Float getMinScore() {
            return minScore;
        }

        public void setMinScore(@Nullable Float minScore) {
            this.minScore = minScore;
        }

        public Map<String, Float> getLabelMinScores() {
            return labelMinScores;
        }

        public void setLabelMinScores(Map<String, Float> labelMinScores) {
            this.labelMinScores = labelMinScores == null ? Map.of() : labelMinScores;
        }

        @Nullable
        public List<String> getKeepPatterns() {
            return keepPatterns;
        }

        public void setKeepPatterns(@Nullable List<String> keepPatterns) {
            this.keepPatterns = keepPatterns;
        }
    }

    public enum PiiSource {
        ZERO_SHOT,
        NAMED_ENTITY_RECOGNIZER
    }

    @ConfigurationProperties("langchain4j.ocr-document-parser")
    public static class OcrDocumentParserProperties {

        private boolean enabled = false;

        @Nullable
        private Float minConfidence;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        @Nullable
        public Float getMinConfidence() {
            return minConfidence;
        }

        public void setMinConfidence(@Nullable Float minConfidence) {
            this.minConfidence = minConfidence;
        }
    }

    @ConfigurationProperties("langchain4j.audio-document-parser")
    public static class AudioDocumentParserProperties {

        private boolean enabled = false;

        @Nullable
        private Integer mergeSegments;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        @Nullable
        public Integer getMergeSegments() {
            return mergeSegments;
        }

        public void setMergeSegments(@Nullable Integer mergeSegments) {
            this.mergeSegments = mergeSegments;
        }
    }

    @ConfigurationProperties("langchain4j.chat-model")
    public static class ChatModelProperties {

        private boolean enabled = false;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }
    }
}
