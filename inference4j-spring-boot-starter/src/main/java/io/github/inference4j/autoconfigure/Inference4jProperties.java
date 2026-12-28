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
package io.github.inference4j.autoconfigure;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Configuration properties for inference4j tasks.
 *
 * <p>Each task is opt-in: set {@code inference4j.<domain>.<task>.enabled=true}
 * in your application properties to create the corresponding bean.
 */
@ConfigurationProperties(prefix = "inference4j")
public class Inference4jProperties {

	private NlpProperties nlp = new NlpProperties();

	private VisionProperties vision = new VisionProperties();

	private AudioProperties audio = new AudioProperties();

	private MetricsProperties metrics = new MetricsProperties();

	private GenaiProperties genai = new GenaiProperties();

	private ActuatorProperties actuator = new ActuatorProperties();

	private DashboardProperties dashboard = new DashboardProperties();

	public NlpProperties getNlp() {
		return nlp;
	}

	public void setNlp(NlpProperties nlp) {
		this.nlp = nlp;
	}

	public VisionProperties getVision() {
		return vision;
	}

	public void setVision(VisionProperties vision) {
		this.vision = vision;
	}

	public AudioProperties getAudio() {
		return audio;
	}

	public void setAudio(AudioProperties audio) {
		this.audio = audio;
	}

	public MetricsProperties getMetrics() {
		return metrics;
	}

	public void setMetrics(MetricsProperties metrics) {
		this.metrics = metrics;
	}

	public GenaiProperties getGenai() {
		return genai;
	}

	public void setGenai(GenaiProperties genai) {
		this.genai = genai;
	}

	public ActuatorProperties getActuator() {
		return actuator;
	}

	public void setActuator(ActuatorProperties actuator) {
		this.actuator = actuator;
	}

	public DashboardProperties getDashboard() {
		return dashboard;
	}

	public void setDashboard(DashboardProperties dashboard) {
		this.dashboard = dashboard;
	}

	public static class NlpProperties {

		private TaskProperties textClassifier = new TaskProperties(
				"inference4j/distilbert-base-uncased-finetuned-sst-2-english");

		private TaskProperties textEmbedder = new TaskProperties();

		private SearchRerankerProperties searchReranker = new SearchRerankerProperties();

		private TaskProperties namedEntityRecognizer = new TaskProperties("inference4j/distilbert-NER");

		private DecisionModelProperties decisionModel = new DecisionModelProperties();

		public TaskProperties getTextClassifier() {
			return textClassifier;
		}

		public void setTextClassifier(TaskProperties textClassifier) {
			this.textClassifier = textClassifier;
		}

		public TaskProperties getTextEmbedder() {
			return textEmbedder;
		}

		public void setTextEmbedder(TaskProperties textEmbedder) {
			this.textEmbedder = textEmbedder;
		}

		public SearchRerankerProperties getSearchReranker() {
			return searchReranker;
		}

		public void setSearchReranker(SearchRerankerProperties searchReranker) {
			this.searchReranker = searchReranker;
		}

		public TaskProperties getNamedEntityRecognizer() {
			return namedEntityRecognizer;
		}

		public void setNamedEntityRecognizer(TaskProperties namedEntityRecognizer) {
			this.namedEntityRecognizer = namedEntityRecognizer;
		}

		public DecisionModelProperties getDecisionModel() {
			return decisionModel;
		}

		public void setDecisionModel(DecisionModelProperties decisionModel) {
			this.decisionModel = decisionModel;
		}

	}

	/**
	 * Properties for the opt-in {@code DecisionModel} bean ({@code GliclassDecisionModel}).
	 */
	public static class DecisionModelProperties extends TaskProperties {

		private Integer maxLength;

		private Float yesNoThreshold;

		public DecisionModelProperties() {
			super("inference4j/gliclass-v4-edge");
		}

		public Integer getMaxLength() {
			return maxLength;
		}

		public void setMaxLength(Integer maxLength) {
			this.maxLength = maxLength;
		}

		public Float getYesNoThreshold() {
			return yesNoThreshold;
		}

		public void setYesNoThreshold(Float yesNoThreshold) {
			this.yesNoThreshold = yesNoThreshold;
		}

	}

	/**
	 * The search reranker: which wrapper builds the bean, and which model it loads.
	 *
	 * <p>When {@code model-id} is not set, the chosen model's own default repository is used, so switching
	 * {@code model} to {@code bge} alone loads {@code inference4j/bge-reranker-v2-m3}.
	 */
	public static class SearchRerankerProperties extends TaskProperties {

		/** The reranker to build. */
		private SearchRerankerModel model = SearchRerankerModel.MINILM;

		public SearchRerankerModel getModel() {
			return model;
		}

		public void setModel(SearchRerankerModel model) {
			this.model = model;
		}

		/**
		 * Returns the configured model id, or the model's default repository when none is set.
		 */
		@Override
		public String getModelId() {
			String modelId = super.getModelId();
			if (modelId != null && !modelId.isBlank()) {
				return modelId;
			}
			return model.getDefaultModelId();
		}

	}

	/**
	 * The cross-encoder models the starter can build a {@code SearchReranker} from.
	 */
	public enum SearchRerankerModel {

		/** ms-marco-MiniLM-L-6-v2 through {@code MiniLMSearchReranker}: 91 MB, English (Apache-2.0). */
		MINILM("inference4j/ms-marco-MiniLM-L-6-v2"),

		/**
		 * bge-reranker-v2-m3 through {@code BgeSearchReranker}: int8, 571 MB, multilingual (Apache-2.0). Set
		 * {@code model-id} to {@code inference4j/bge-reranker-v2-m3-fp16} for the fp16 weights.
		 */
		BGE("inference4j/bge-reranker-v2-m3");

		private final String defaultModelId;

		SearchRerankerModel(String defaultModelId) {
			this.defaultModelId = defaultModelId;
		}

		/**
		 * Returns the model loaded when {@code model-id} is not set.
		 *
		 * @return the default HuggingFace model id for this model
		 */
		public String getDefaultModelId() {
			return defaultModelId;
		}

	}

	public static class VisionProperties {

		private TaskProperties imageClassifier = new TaskProperties("inference4j/resnet50-v1-7");

		private ObjectDetectorProperties objectDetector = new ObjectDetectorProperties();

		private TaskProperties textDetector = new TaskProperties("inference4j/craft-mlt-25k");

		private PoseDetectorProperties poseDetector = new PoseDetectorProperties();

		public TaskProperties getImageClassifier() {
			return imageClassifier;
		}

		public void setImageClassifier(TaskProperties imageClassifier) {
			this.imageClassifier = imageClassifier;
		}

		public ObjectDetectorProperties getObjectDetector() {
			return objectDetector;
		}

		public void setObjectDetector(ObjectDetectorProperties objectDetector) {
			this.objectDetector = objectDetector;
		}

		public TaskProperties getTextDetector() {
			return textDetector;
		}

		public void setTextDetector(TaskProperties textDetector) {
			this.textDetector = textDetector;
		}

		public PoseDetectorProperties getPoseDetector() {
			return poseDetector;
		}

		public void setPoseDetector(PoseDetectorProperties poseDetector) {
			this.poseDetector = poseDetector;
		}

	}

	/**
	 * The human pose detector: an {@code RtmoPoseDetector}, RTMO-s trained on COCO only by default.
	 */
	public static class PoseDetectorProperties extends TaskProperties {

		/**
		 * The lowest person score a pose is returned for; unset keeps the builder's default (0.5).
		 */
		private Float confidenceThreshold;

		public PoseDetectorProperties() {
			super("inference4j/rtmo-s-coco");
		}

		public Float getConfidenceThreshold() {
			return confidenceThreshold;
		}

		public void setConfidenceThreshold(Float confidenceThreshold) {
			this.confidenceThreshold = confidenceThreshold;
		}

	}

	public static class AudioProperties {

		private TaskProperties speechRecognizer = new TaskProperties("inference4j/wav2vec2-base-960h");

		private TaskProperties vad = new TaskProperties("inference4j/silero-vad");

		private SpeechSynthesizerProperties speechSynthesizer = new SpeechSynthesizerProperties();

		public TaskProperties getSpeechRecognizer() {
			return speechRecognizer;
		}

		public void setSpeechRecognizer(TaskProperties speechRecognizer) {
			this.speechRecognizer = speechRecognizer;
		}

		public TaskProperties getVad() {
			return vad;
		}

		public void setVad(TaskProperties vad) {
			this.vad = vad;
		}

		public SpeechSynthesizerProperties getSpeechSynthesizer() {
			return speechSynthesizer;
		}

		public void setSpeechSynthesizer(SpeechSynthesizerProperties speechSynthesizer) {
			this.speechSynthesizer = speechSynthesizer;
		}

	}

	/**
	 * The text-to-speech synthesizer: which wrapper builds the bean, which model it loads, and its default voice,
	 * speed and chunk size. Unset settings keep the builder's defaults.
	 *
	 * <p>When {@code model-id} is not set, the chosen model's own default repository is used, so switching
	 * {@code model} to {@code kokoro} alone loads {@code inference4j/kokoro-82m-v1.0}.
	 */
	public static class SpeechSynthesizerProperties extends TaskProperties {

		/** The synthesizer to build. */
		private SpeechSynthesizerModel model = SpeechSynthesizerModel.KITTEN;

		/** The default voice, by id or name; unset keeps the model's default voice. */
		private String voice;

		/** The default speaking rate: 1 is normal, above 1 faster; unset keeps the model's default (1). */
		private Float speed;

		/**
		 * The most phonemes one model call speaks, so streamed chunks arrive sooner; unset keeps the model's own
		 * limit.
		 */
		private Integer maxChunkPhonemes;

		public SpeechSynthesizerModel getModel() {
			return model;
		}

		public void setModel(SpeechSynthesizerModel model) {
			this.model = model;
		}

		public String getVoice() {
			return voice;
		}

		public void setVoice(String voice) {
			this.voice = voice;
		}

		public Float getSpeed() {
			return speed;
		}

		public void setSpeed(Float speed) {
			this.speed = speed;
		}

		public Integer getMaxChunkPhonemes() {
			return maxChunkPhonemes;
		}

		public void setMaxChunkPhonemes(Integer maxChunkPhonemes) {
			this.maxChunkPhonemes = maxChunkPhonemes;
		}

		/**
		 * Returns the configured model id, or the model's default repository when none is set.
		 */
		@Override
		public String getModelId() {
			String modelId = super.getModelId();
			if (modelId != null && !modelId.isBlank()) {
				return modelId;
			}
			return model.getDefaultModelId();
		}

	}

	/**
	 * The text-to-speech models the starter can build a {@code SpeechSynthesizer} from.
	 */
	public enum SpeechSynthesizerModel {

		/** Kitten TTS 2 through {@code KittenSynthesizer}: nano, 17 MB, 10 voices (Apache-2.0). */
		KITTEN("inference4j/kitten-tts-2-nano-en"),

		/** Kokoro 82M v1.0 through {@code KokoroSynthesizer}: 92 MB, 28 voices (Apache-2.0). */
		KOKORO("inference4j/kokoro-82m-v1.0");

		private final String defaultModelId;

		SpeechSynthesizerModel(String defaultModelId) {
			this.defaultModelId = defaultModelId;
		}

		/**
		 * Returns the model loaded when {@code model-id} is not set.
		 *
		 * @return the default HuggingFace model id for this model
		 */
		public String getDefaultModelId() {
			return defaultModelId;
		}

	}

	public static class MetricsProperties {

		private boolean enabled = true;

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

	}

	/**
	 * Actuator endpoints; used only when Spring Boot Actuator is on the classpath.
	 */
	public static class ActuatorProperties {

		private ModelsEndpointProperties models = new ModelsEndpointProperties();

		public ModelsEndpointProperties getModels() {
			return models;
		}

		public void setModels(ModelsEndpointProperties models) {
			this.models = models;
		}

	}

	/**
	 * The {@code models} endpoint over the model cache. Exposing it and allowing its write operations is configured
	 * with the usual {@code management.endpoint.models.*} and {@code management.endpoints.web.exposure.*} properties.
	 */
	public static class ModelsEndpointProperties {

		/** Whether to create the {@code models} endpoint bean. */
		private boolean enabled = true;

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

	}

	/**
	 * The local dashboard, a web page over the model cache; used only in a Spring MVC web application.
	 */
	public static class DashboardProperties {

		/** Whether to serve the dashboard. */
		private boolean enabled = false;

		/** The path the dashboard is served at; its JSON API is under {@code <path>/api}. */
		private String path = "/inference4j";

		/** Whether the dashboard only reads; when {@code false}, it can update, evict and prune cached models. */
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

	/**
	 * Generative models from {@code inference4j-genai}; used only when that module is on the classpath.
	 */
	public static class GenaiProperties {

		private GenerationProperties textGenerator = new GenerationProperties("phi-3-mini");

		private GenerationProperties visionLanguage = new GenerationProperties("phi-3.5-vision");

		private WhisperProperties whisper = new WhisperProperties();

		public GenerationProperties getTextGenerator() {
			return textGenerator;
		}

		public void setTextGenerator(GenerationProperties textGenerator) {
			this.textGenerator = textGenerator;
		}

		public GenerationProperties getVisionLanguage() {
			return visionLanguage;
		}

		public void setVisionLanguage(GenerationProperties visionLanguage) {
			this.visionLanguage = visionLanguage;
		}

		public WhisperProperties getWhisper() {
			return whisper;
		}

		public void setWhisper(WhisperProperties whisper) {
			this.whisper = whisper;
		}

	}

	/**
	 * A generative model chosen by preset name, with optional generation settings. Unset settings keep
	 * the builder's defaults.
	 */
	public static class GenerationProperties {

		private boolean enabled = false;

		private String model;

		private Integer maxLength;

		private Double temperature;

		private Integer topK;

		private Double topP;

		public GenerationProperties() {
		}

		public GenerationProperties(String defaultModel) {
			this.model = defaultModel;
		}

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

		public String getModel() {
			return model;
		}

		public void setModel(String model) {
			this.model = model;
		}

		public Integer getMaxLength() {
			return maxLength;
		}

		public void setMaxLength(Integer maxLength) {
			this.maxLength = maxLength;
		}

		public Double getTemperature() {
			return temperature;
		}

		public void setTemperature(Double temperature) {
			this.temperature = temperature;
		}

		public Integer getTopK() {
			return topK;
		}

		public void setTopK(Integer topK) {
			this.topK = topK;
		}

		public Double getTopP() {
			return topP;
		}

		public void setTopP(Double topP) {
			this.topP = topP;
		}

	}

	public static class WhisperProperties {

		private boolean enabled = false;

		private String modelId = "inference4j/whisper-small-genai";

		private String language = "en";

		private String task = "transcribe";

		private Integer maxLength;

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

		public String getModelId() {
			return modelId;
		}

		public void setModelId(String modelId) {
			this.modelId = modelId;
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

		public Integer getMaxLength() {
			return maxLength;
		}

		public void setMaxLength(Integer maxLength) {
			this.maxLength = maxLength;
		}

	}

	public static class TaskProperties {

		private boolean enabled = false;

		private String modelId;

		public TaskProperties() {
		}

		public TaskProperties(String defaultModelId) {
			this.modelId = defaultModelId;
		}

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

		public String getModelId() {
			return modelId;
		}

		public void setModelId(String modelId) {
			this.modelId = modelId;
		}

	}

	/**
	 * The object detector: which wrapper builds the bean, and which model it loads.
	 *
	 * <p>When {@code model-id} is not set, the chosen architecture's own default model is used, so
	 * switching {@code architecture} to {@code yolov8} alone loads {@code inference4j/yolov8n} rather
	 * than the D-FINE weights.
	 */
	public static class ObjectDetectorProperties extends TaskProperties {

		private ObjectDetectorArchitecture architecture = ObjectDetectorArchitecture.DETR;

		public ObjectDetectorArchitecture getArchitecture() {
			return architecture;
		}

		public void setArchitecture(ObjectDetectorArchitecture architecture) {
			this.architecture = architecture;
		}

		/**
		 * Returns the configured model id, or the architecture's default model when none is set.
		 */
		@Override
		public String getModelId() {
			String modelId = super.getModelId();
			if (modelId != null && !modelId.isBlank()) {
				return modelId;
			}
			return architecture.getDefaultModelId();
		}

	}

	/**
	 * The detector families the starter can build an {@code ObjectDetector} from.
	 */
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

		/**
		 * Returns the model loaded when {@code model-id} is not set.
		 *
		 * @return the default HuggingFace model id for this architecture
		 */
		public String getDefaultModelId() {
			return defaultModelId;
		}

	}

}
