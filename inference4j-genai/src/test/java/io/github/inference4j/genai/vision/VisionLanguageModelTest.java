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
package io.github.inference4j.genai.vision;

import ai.onnxruntime.genai.GeneratorParams;
import ai.onnxruntime.genai.Model;
import ai.onnxruntime.genai.MultiModalProcessor;
import io.github.inference4j.genai.ModelSources;
import io.github.inference4j.genai.vision.VisionInput;
import io.github.inference4j.genai.vision.VisionLanguageModel;
import io.github.inference4j.generation.ChatTemplate;
import io.github.inference4j.generation.GenerationResult;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.MockedConstruction;

import java.nio.file.Path;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.*;

class VisionLanguageModelTest {

	private static final ChatTemplate PHI3V_TEMPLATE =
			msg -> "<|user|>\n<|image_1|>\n" + msg + "\n<|end|>\n<|assistant|>\n";

	@Test
	void parseOutput_stripsWhitespaceAndWrapsInResult() {
		Model model = mock(Model.class);
		MultiModalProcessor processor = mock(MultiModalProcessor.class);

		VisionLanguageModel vlm = new VisionLanguageModel(
				model, processor, PHI3V_TEMPLATE, 1024, 0.0, 0, 0.0);

		GenerationResult result = vlm.parseOutput(
				"  A cat sitting on a mat.  ",
				new VisionInput(Path.of("cat.jpg"), "Describe this image."),
				700, 10, 250);

		assertThat(result.text()).isEqualTo("A cat sitting on a mat.");
		assertThat(result.generatedTokens()).isEqualTo(10);
		assertThat(result.duration()).isEqualTo(java.time.Duration.ofMillis(250));
	}

	@Test
	void defaultTemperatureTurnsSamplingOff() throws Exception {
		VisionLanguageModel vlm = new VisionLanguageModel(
				mock(Model.class), mock(MultiModalProcessor.class), PHI3V_TEMPLATE, 1024, 0.0, 0, 0.0);

		try (MockedConstruction<GeneratorParams> constructed = mockConstruction(GeneratorParams.class)) {
			vlm.createParams();

			GeneratorParams params = constructed.constructed().get(0);
			verify(params).setSearchOption("do_sample", false);
			verify(params).setSearchOption("max_length", 1024);
			verify(params, never()).setSearchOption(eq("temperature"), anyDouble());
		}
	}

	@Test
	void positiveTemperatureTurnsSamplingOn() throws Exception {
		VisionLanguageModel vlm = new VisionLanguageModel(
				mock(Model.class), mock(MultiModalProcessor.class), PHI3V_TEMPLATE, 1024, 0.7, 20, 0.8);

		try (MockedConstruction<GeneratorParams> constructed = mockConstruction(GeneratorParams.class)) {
			vlm.createParams();

			GeneratorParams params = constructed.constructed().get(0);
			verify(params).setSearchOption("do_sample", true);
			verify(params).setSearchOption("temperature", 0.7);
			verify(params).setSearchOption("top_k", 20);
			verify(params).setSearchOption("top_p", 0.8);
		}
	}

	@Test
	void maxLengthDefaultsToThePresets() throws Exception {
		assertThat(maxLengthOf(VisionLanguageModel.builder().model(ModelSources.qwen3Vl2B()))).isEqualTo(2048);
		assertThat(maxLengthOf(VisionLanguageModel.builder().model(ModelSources.phi3Vision()))).isEqualTo(4096);
		assertThat(maxLengthOf(VisionLanguageModel.builder().chatTemplate(PHI3V_TEMPLATE))).isEqualTo(4096);
	}

	@Test
	void anExplicitMaxLengthWinsOverThePreset() throws Exception {
		assertThat(maxLengthOf(VisionLanguageModel.builder().model(ModelSources.qwen3Vl2B()).maxLength(3000)))
				.isEqualTo(3000);
	}

	@Test
	void builderRejectsANonPositiveMaxLength() {
		assertThatThrownBy(() -> VisionLanguageModel.builder().maxLength(0))
				.isInstanceOf(IllegalArgumentException.class);
	}

	private static int maxLengthOf(VisionLanguageModel.Builder builder) throws Exception {
		builder.model = mock(Model.class);
		builder.processor = mock(MultiModalProcessor.class);
		VisionLanguageModel vlm = builder.build();
		try (MockedConstruction<GeneratorParams> constructed = mockConstruction(GeneratorParams.class)) {
			vlm.createParams();
			ArgumentCaptor<Double> value = ArgumentCaptor.forClass(Double.class);
			verify(constructed.constructed().get(0)).setSearchOption(eq("max_length"), value.capture());
			return value.getValue().intValue();
		}
	}

	@Test
	void closeReleasesProcessorAndModel() {
		Model model = mock(Model.class);
		MultiModalProcessor processor = mock(MultiModalProcessor.class);

		VisionLanguageModel vlm = new VisionLanguageModel(
				model, processor, PHI3V_TEMPLATE, 1024, 0.0, 0, 0.0);
		vlm.close();

		verify(processor).close();
		verify(model).close();
	}

	@Test
	void builderRequiresModelOrModelSource() {
		assertThatThrownBy(() -> VisionLanguageModel.builder().build())
				.isInstanceOf(IllegalStateException.class);
	}

	@Test
	void builderRequiresChatTemplateWhenModelIdProvided() {
		assertThatThrownBy(() -> VisionLanguageModel.builder()
						.modelId("some/model")
						.build())
				.isInstanceOf(IllegalStateException.class);
	}

	@Test
	void builderAcceptsModelAndProcessorDirectly() {
		Model model = mock(Model.class);
		MultiModalProcessor processor = mock(MultiModalProcessor.class);

		VisionLanguageModel.Builder builder = VisionLanguageModel.builder()
				.chatTemplate(PHI3V_TEMPLATE);
		builder.model = model;
		builder.processor = processor;

		VisionLanguageModel vlm = builder.build();
		assertThat(vlm).isNotNull();
	}

	@Test
	void visionInput_recordProperties() {
		Path path = Path.of("photo.jpg");
		VisionInput input = new VisionInput(path, "What is this?");

		assertThat(input.imagePath()).isEqualTo(path);
		assertThat(input.prompt()).isEqualTo("What is this?");
	}
}
