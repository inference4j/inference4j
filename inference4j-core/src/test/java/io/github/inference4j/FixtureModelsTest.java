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
package io.github.inference4j;

import io.github.inference4j.exception.InferenceException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * The contract of each test fixture in {@code src/test/resources/fixtures}, checked on the Java ONNX Runtime the
 * library ships with: input names, shapes and types, and the result of one canonical input.
 */
class FixtureModelsTest {

    @TempDir
    Path dir;

    @Test
    void tokensEchoReturnsEachUnmaskedTokenId() {
        try (InferenceSession session = open("tokens-echo")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask");
            assertTokenInputs(session, "input_ids", "attention_mask");

            Map<String, Tensor> outputs = session.run(tokens(new long[]{5, 6, 7}, new long[]{1, 1, 0}, null));

            assertThat(outputs).containsOnlyKeys("logits");
            assertThat(outputs.get("logits").shape()).containsExactly(1, 3);
            assertThat(outputs.get("logits").toFloats()).containsExactly(5f, 6f, 0f);
        }
    }

    @Test
    void tokensEchoTypesAddsAThousandPerTokenType() {
        try (InferenceSession session = open("tokens-echo-types")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask", "token_type_ids");
            assertTokenInputs(session, "input_ids", "attention_mask", "token_type_ids");

            Map<String, Tensor> outputs = session.run(
                    tokens(new long[]{5, 6, 7}, new long[]{1, 1, 1}, new long[]{0, 1, 1}));

            assertThat(outputs.get("logits").toFloats()).containsExactly(5f, 1006f, 1007f);
        }
    }

    @Test
    void tokensOneHotPutsTenAtEachTokenId() {
        try (InferenceSession session = open("tokens-onehot")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask");
            assertTokenInputs(session, "input_ids", "attention_mask");

            Map<String, Tensor> outputs = session.run(tokens(new long[]{0, 15, 3}, new long[]{1, 1, 0}, null));

            assertThat(outputs).containsOnlyKeys("last_hidden_state");
            Tensor hidden = outputs.get("last_hidden_state");
            assertThat(hidden.shape()).containsExactly(1, 3, 16);
            float[][] rows = hidden.toFloats3D()[0];
            assertThat(rows[0][0]).isEqualTo(10f);
            assertThat(rows[1][15]).isEqualTo(10f);
            assertThat(rows[2]).containsOnly(0f);
            assertThat(sum(rows[0]) + sum(rows[1])).isEqualTo(20f);
        }
    }

    @Test
    void tokensOneHotTypesAddsTheTokenTypeToEveryDimension() {
        try (InferenceSession session = open("tokens-onehot-types")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask", "token_type_ids");
            assertTokenInputs(session, "input_ids", "attention_mask", "token_type_ids");

            Tensor hidden = session.run(tokens(new long[]{0, 1}, new long[]{1, 1}, new long[]{0, 1}))
                    .get("last_hidden_state");

            float[][] rows = hidden.toFloats3D()[0];
            assertThat(rows[0][0]).isEqualTo(10f);
            assertThat(rows[0][1]).isZero();
            assertThat(rows[1][1]).isEqualTo(11f);
            assertThat(rows[1][0]).isEqualTo(1f);
        }
    }

    @Test
    void tokensPassageSumAddsTheSecondSegmentIds() {
        try (InferenceSession session = open("tokens-passage-sum")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask", "token_type_ids");
            assertTokenInputs(session, "input_ids", "attention_mask", "token_type_ids");

            Tensor logits = session.run(tokens(new long[]{9, 7, 9, 2, 1}, new long[]{1, 1, 1, 1, 1},
                    new long[]{0, 0, 0, 1, 1})).get("logits");

            assertThat(logits.shape()).containsExactly(1, 1);
            assertThat(logits.toFloats()).containsExactly(3f);
        }
    }

    @Test
    void tokensPositionSumWeighsEachUnmaskedTokenByItsPosition() {
        try (InferenceSession session = open("tokens-position-sum")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask");
            assertTokenInputs(session, "input_ids", "attention_mask");

            long[] shape = {2, 3};
            Map<String, Tensor> inputs = new LinkedHashMap<>();
            inputs.put("input_ids", Tensor.fromLongs(new long[]{5, 6, 7, 1, 2, 9}, shape));
            inputs.put("attention_mask", Tensor.fromLongs(new long[]{1, 1, 1, 1, 1, 0}, shape));
            Tensor logits = session.run(inputs).get("logits");

            assertThat(logits.shape()).containsExactly(2, 1);
            assertThat(logits.toFloats()).containsExactly(new float[]{0.038f, 0.005f}, within(1e-6f));
        }
    }

    @Test
    void depthChannelSumAddsTheChannels() {
        try (InferenceSession session = open("depth-channel-sum")) {
            assertThat(session.inputNames()).containsExactly("pixel_values");
            assertThat(session.inputShape("pixel_values")).containsExactly(-1, 3, -1, -1);

            float[] pixels = {1, 2, 3, 4, 10, 20, 30, 40, 100, 200, 300, 400};
            Tensor depth = session.run(Map.of("pixel_values", Tensor.fromFloats(pixels, new long[]{1, 3, 2, 2})))
                    .get("predicted_depth");

            assertThat(depth.shape()).containsExactly(1, 2, 2);
            assertThat(depth.toFloats()).containsExactly(111f, 222f, 333f, 444f);
        }
    }

    @Test
    void sam2EncoderReturnsThreeChannelMeans() {
        try (InferenceSession session = open("sam2-encoder")) {
            assertThat(session.inputNames()).containsExactly("pixel_values");
            assertThat(session.inputShape("pixel_values")).containsExactly(1, 3, 1024, 1024);

            Map<String, Tensor> outputs = session.run(Map.of("pixel_values", sam2Pixels()));

            assertThat(outputs).containsOnlyKeys("image_embeddings.0", "image_embeddings.1", "image_embeddings.2");
            for (Tensor embedding : outputs.values()) {
                assertThat(embedding.shape()).containsExactly(1, 3, 1, 1);
                assertThat(embedding.toFloats()).containsExactly(1f, 2f, 3f);
            }
        }
    }

    @Test
    void sam2DecoderScoresByBoxAndRequiresEveryInput() {
        try (InferenceSession session = open("sam2-decoder")) {
            assertThat(session.inputNames()).containsExactlyInAnyOrder("image_embeddings.0", "image_embeddings.1",
                    "image_embeddings.2", "input_points", "input_labels", "input_boxes");
            assertThat(session.inputShape("input_points")).containsExactly(1, 1, -1, 2);
            assertThat(session.inputType("input_labels")).isEqualTo(TensorType.LONG);
            assertThat(session.inputShape("input_boxes")).containsExactly(1, -1, 4);

            Map<String, Tensor> inputs = sam2DecoderInputs();
            Map<String, Tensor> outputs = session.run(inputs);

            assertThat(outputs.get("iou_scores").shape()).containsExactly(1, 1, 3);
            assertThat(outputs.get("iou_scores").toFloats())
                    .containsExactly(new float[]{0.3f, 1.0f, 0.6f}, within(1e-6f));
            assertThat(outputs.get("pred_masks").shape()).containsExactly(1, 1, 3, 2, 2);
            assertThat(outputs.get("pred_masks").toFloats())
                    .containsExactly(-1, -1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1);

            for (String name : inputs.keySet()) {
                Map<String, Tensor> missing = new HashMap<>(inputs);
                missing.remove(name);
                assertThatThrownBy(() -> session.run(missing)).as(name).isInstanceOf(InferenceException.class);
            }
        }
    }

    @Test
    void yoloV8OnePersonReturnsOneCandidate() {
        try (InferenceSession session = open("yolov8-one-person")) {
            assertThat(session.inputNames()).containsExactly("images");
            assertThat(session.inputShape("images")).containsExactly(1, 3, 32, 32);

            Tensor output = session.run(Map.of("images", zeros(1, 3, 32, 32))).get("output0");

            assertThat(output.shape()).containsExactly(1, 9, 1);
            assertThat(output.toFloats()).containsExactly(16f, 16f, 20f, 20f, 0.9f, 0.1f, 0f, 0f, 0f);
        }
    }

    @Test
    void yolo26OnePersonReturnsOneQuery() {
        try (InferenceSession session = open("yolo26-one-person")) {
            assertThat(session.inputNames()).containsExactly("images");
            assertThat(session.inputShape("images")).containsExactly(1, 3, 32, 32);

            Map<String, Tensor> outputs = session.run(Map.of("images", zeros(1, 3, 32, 32)));

            assertThat(outputs.get("logits").shape()).containsExactly(1, 1, 5);
            assertThat(outputs.get("logits").toFloats()).containsExactly(3f, -5f, -5f, -5f, -5f);
            assertThat(outputs.get("pred_boxes").shape()).containsExactly(1, 1, 4);
            assertThat(outputs.get("pred_boxes").toFloats()).containsExactly(0.5f, 0.5f, 0.25f, 0.25f);
        }
    }

    @Test
    void rtmoPeopleReturnsFourCandidatesAndAPaddingRow() {
        try (InferenceSession session = open("rtmo-people")) {
            assertThat(session.inputNames()).containsExactly("input");
            assertThat(session.inputShape("input")).containsExactly(1, 3, 32, 32);

            Map<String, Tensor> outputs = session.run(Map.of("input", zeros(1, 3, 32, 32)));

            assertThat(outputs.get("dets").shape()).containsExactly(1, 5, 5);
            assertThat(Arrays.copyOfRange(outputs.get("dets").toFloats(), 5, 10))
                    .containsExactly(2f, 2f, 14f, 28f, 0.9f);
            assertThat(outputs.get("keypoints").shape()).containsExactly(1, 5, 17, 3);
            float[] keypoints = outputs.get("keypoints").toFloats();
            int rowTwoJointThree = (2 * 17 + 3) * 3;
            assertThat(Arrays.copyOfRange(keypoints, rowTwoJointThree, rowTwoJointThree + 3))
                    .containsExactly(6.5f, 6f, 0.1f);
            assertThat(outputs.get("dets").toFloats()[24]).isZero();
        }
    }

    @Test
    void wav2Vec2AbcReturnsFiveSteps() {
        try (InferenceSession session = open("wav2vec2-abc")) {
            assertThat(session.inputNames()).containsExactly("input_values");
            assertThat(session.inputShape("input_values")).containsExactly(1, -1);

            Tensor logits = session.run(Map.of("input_values", zeros(1, 7))).get("logits");

            assertThat(logits.shape()).containsExactly(1, 5, 5);
            float[][] steps = logits.toFloats3D()[0];
            int[] argmax = new int[steps.length];
            for (int t = 0; t < steps.length; t++) {
                for (int k = 1; k < steps[t].length; k++) {
                    if (steps[t][k] > steps[t][argmax[t]]) {
                        argmax[t] = k;
                    }
                }
            }
            assertThat(argmax).containsExactly(1, 0, 2, 0, 3);
        }
    }

    @Test
    void sileroVadScoresTheLastSampleAndAdvancesTheState() {
        try (InferenceSession session = open("silero-vad")) {
            assertThat(session.inputNames()).containsExactly("input", "state", "sr");
            assertThat(session.inputShape("input")).containsExactly(1, -1);
            assertThat(session.inputShape("state")).containsExactly(2, 1, 128);
            assertThat(session.inputShape("sr")).isEmpty();
            assertThat(session.inputType("sr")).isEqualTo(TensorType.LONG);

            float[] input = new float[576];
            input[0] = 1f;
            input[575] = 0.3f;
            float[] state = new float[256];
            Arrays.fill(state, 2f);
            Map<String, Tensor> inputs = new LinkedHashMap<>();
            inputs.put("input", Tensor.fromFloats(input, new long[]{1, 576}));
            inputs.put("state", Tensor.fromFloats(state, new long[]{2, 1, 128}));
            inputs.put("sr", Tensor.fromLongs(new long[]{16000}, new long[]{}));

            Map<String, Tensor> outputs = session.run(inputs);

            assertThat(outputs.get("output").shape()).containsExactly(1, 1);
            assertThat(outputs.get("output").toFloats()[0]).isCloseTo(0.3f + 0.02f + 0.001f, within(1e-6f));
            assertThat(outputs.get("stateN").shape()).containsExactly(2, 1, 128);
            assertThat(outputs.get("stateN").toFloats()).containsOnly(3f);

            inputs.remove("sr");
            assertThatThrownBy(() -> session.run(inputs)).isInstanceOf(InferenceException.class);
        }
    }

    @Test
    void clipVisionAveragesEachChannel() {
        try (InferenceSession session = open("clip-vision")) {
            assertThat(session.inputNames()).containsExactly("pixel_values");
            assertThat(session.inputShape("pixel_values")).containsExactly(-1, 3, -1, -1);

            float[] pixels = {1, 3, 2, 6, 0, 0};
            Tensor embeds = session.run(Map.of("pixel_values", Tensor.fromFloats(pixels, new long[]{1, 3, 1, 2})))
                    .get("image_embeds");

            assertThat(embeds.shape()).containsExactly(1, 3);
            assertThat(embeds.toFloats()).containsExactly(2f, 4f, 0f);
        }
    }

    @Test
    void clipTextCountsUnmaskedIdsBelowThree() {
        try (InferenceSession session = open("clip-text")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask");
            assertTokenInputs(session, "input_ids", "attention_mask");

            Tensor embeds = session.run(tokens(new long[]{3, 0, 0, 0, 1, 1, 1, 1, 4, 2},
                    new long[]{1, 1, 1, 1, 1, 1, 1, 1, 1, 0}, null)).get("text_embeds");

            assertThat(embeds.shape()).containsExactly(1, 3);
            assertThat(embeds.toFloats()).containsExactly(3f, 4f, 0f);
        }
    }

    @Test
    void clipTextFixedTakesOneSequenceOf77Tokens() {
        try (InferenceSession session = open("clip-text-fixed")) {
            assertThat(session.inputNames()).containsExactly("input_ids", "attention_mask");
            assertThat(session.inputShape("input_ids")).containsExactly(-1, 77);
            assertThat(session.inputShape("attention_mask")).containsExactly(-1, 77);

            long[] ids = new long[77];
            long[] mask = new long[77];
            long[] given = {3, 0, 1, 1, 2, 4};
            System.arraycopy(given, 0, ids, 0, given.length);
            Arrays.fill(mask, 0, given.length, 1L);
            Tensor embeds = session.run(tokens(ids, mask, null)).get("text_embeds");

            assertThat(embeds.shape()).containsExactly(1, 3);
            assertThat(embeds.toFloats()).containsExactly(1f, 2f, 1f);

            long[] twoIds = new long[2 * 77];
            long[] twoMasks = new long[2 * 77];
            Map<String, Tensor> batch = Map.of(
                    "input_ids", Tensor.fromLongs(twoIds, new long[]{2, 77}),
                    "attention_mask", Tensor.fromLongs(twoMasks, new long[]{2, 77}));
            assertThatThrownBy(() -> session.run(batch)).isInstanceOf(InferenceException.class);
        }
    }

    @Test
    void classifierNhwcReturnsItsInput() {
        try (InferenceSession session = open("classifier-nhwc")) {
            assertThat(session.inputNames()).containsExactly("input");
            assertThat(session.inputShape("input")).containsExactly(1, 32, 32, 3);

            float[] pixels = new float[32 * 32 * 3];
            pixels[2] = 7f;
            Tensor scores = session.run(Map.of("input", Tensor.fromFloats(pixels, new long[]{1, 32, 32, 3})))
                    .get("scores");

            assertThat(scores.shape()).containsExactly(1, 32, 32, 3);
            assertThat(scores.toFloats()).isEqualTo(pixels);
        }
    }

    @Test
    void kittenTtsSpeaksEachTokenForItsDurations() {
        try (InferenceSession session = open("kitten-tts")) {
            assertThat(session.inputNames()).containsExactlyInAnyOrder("input_ids", "style", "speed");
            assertThat(session.inputShape("input_ids")).containsExactly(1, -1);
            assertThat(session.inputShape("style")).containsExactly(1, 256);
            assertThat(session.inputShape("speed")).containsExactly(1);
            float[] style = new float[256];
            style[0] = 0.04f;
            Map<String, Tensor> inputs = new LinkedHashMap<>();
            inputs.put("input_ids", Tensor.fromLongs(new long[]{0, 1, 2, 10, 0}, new long[]{1, 5}));
            inputs.put("style", Tensor.fromFloats(style, new long[]{1, 256}));
            inputs.put("speed", Tensor.fromFloats(new float[]{2f}, new long[]{1}));

            Map<String, Tensor> outputs = session.run(inputs);

            // durations = id % 3 + 1; 4 samples per frame of (style[0] + 0.001 * id) * speed
            assertThat(outputs.get("durations").toLongs()).containsExactly(1, 2, 3, 2, 1);
            float[] waveform = outputs.get("waveform").toFloats();
            assertThat(outputs.get("waveform").shape()).containsExactly(36);
            assertThat(waveform[0]).isCloseTo(0.08f, within(1e-6f));
            assertThat(waveform[4]).isCloseTo(0.082f, within(1e-6f));
            assertThat(waveform[12]).isCloseTo(0.084f, within(1e-6f));
            assertThat(waveform[24]).isCloseTo(0.1f, within(1e-6f));
            assertThat(waveform[35]).isCloseTo(0.08f, within(1e-6f));
        }
    }

    @Test
    void kokoroTtsSpeaksEachTokenForFourSamples() {
        try (InferenceSession session = open("kokoro-tts")) {
            assertThat(session.inputNames()).containsExactlyInAnyOrder("input_ids", "style", "speed");
            assertThat(session.inputShape("input_ids")).containsExactly(1, -1);
            assertThat(session.inputShape("style")).containsExactly(1, 256);
            assertThat(session.inputShape("speed")).containsExactly(1);
            float[] style = new float[256];
            style[0] = 0.04f;
            Map<String, Tensor> inputs = new LinkedHashMap<>();
            inputs.put("input_ids", Tensor.fromLongs(new long[]{0, 1, 2, 0}, new long[]{1, 4}));
            inputs.put("style", Tensor.fromFloats(style, new long[]{1, 256}));
            inputs.put("speed", Tensor.fromFloats(new float[]{2f}, new long[]{1}));

            Map<String, Tensor> outputs = session.run(inputs);

            // 4 samples per token of (style[0] + 0.001 * id) * speed, as [1, samples], no durations
            assertThat(outputs).containsOnlyKeys("waveform");
            float[] waveform = outputs.get("waveform").toFloats();
            assertThat(outputs.get("waveform").shape()).containsExactly(1, 16);
            assertThat(waveform[0]).isCloseTo(0.08f, within(1e-6f));
            assertThat(waveform[4]).isCloseTo(0.082f, within(1e-6f));
            assertThat(waveform[8]).isCloseTo(0.084f, within(1e-6f));
            assertThat(waveform[15]).isCloseTo(0.08f, within(1e-6f));
        }
    }

    @Test
    void trOcrEncoderReturnsTheImageMeanAsOnePosition() {
        try (InferenceSession session = open("trocr-encoder")) {
            assertThat(session.inputNames()).containsExactly("pixel_values");
            assertThat(session.inputShape("pixel_values")).containsExactly(-1, 3, -1, -1);

            float[] pixels = {1, 3, 2, 6, 0, 0};
            Tensor hidden = session.run(Map.of("pixel_values", Tensor.fromFloats(pixels, new long[]{1, 3, 1, 2})))
                    .get("last_hidden_state");

            assertThat(hidden.shape()).containsExactly(1, 1, 1);
            assertThat(hidden.toFloats()).containsExactly(2f);
        }
    }

    @Test
    void trOcrDecoderStepsByTheRoundedHiddenStatePlusTwo() {
        try (InferenceSession session = open("trocr-decoder")) {
            // No encoder_attention_mask: a vision encoder-decoder has nothing to mask
            assertThat(session.inputNames()).containsExactly("input_ids", "encoder_hidden_states");

            Map<String, Tensor> outputs = session.run(Map.of(
                    "input_ids", Tensor.fromLongs(new long[]{2}, new long[]{1, 1}),
                    "encoder_hidden_states", Tensor.fromFloats(new float[]{0.9f}, new long[]{1, 1, 1})));

            // stride 3: 2 + 3 = 5
            assertThat(outputs).containsOnlyKeys("logits", "present.0.decoder.key", "present.0.decoder.value",
                    "present.0.encoder.key", "present.0.encoder.value");
            assertThat(outputs.get("logits").shape()).containsExactly(1, 1, 8);
            assertThat(outputs.get("logits").toFloats()).containsExactly(0f, 0f, 0f, 0f, 0f, 1f, 0f, 0f);
            assertThat(outputs.get("present.0.encoder.key").shape()).containsExactly(1, 1, 1, 1);
            assertThat(outputs.get("present.0.encoder.key").toFloats()).containsExactly(3f);
            assertThat(outputs.get("present.0.decoder.key").shape()).containsExactly(1, 1, 1, 1);
            assertThat(outputs.get("present.0.decoder.key").toFloats()).containsExactly(2f);
        }
    }

    @Test
    void trOcrDecoderWithPastPeaksAtTheNumberOfCachedTokens() {
        try (InferenceSession session = open("trocr-decoder-with-past")) {
            assertThat(session.inputNames()).containsExactly("input_ids",
                    "past_key_values.0.decoder.key", "past_key_values.0.decoder.value",
                    "past_key_values.0.encoder.key", "past_key_values.0.encoder.value");
            Tensor stride = Tensor.fromFloats(new float[]{3f}, new long[]{1, 1, 1, 1});
            Tensor seen = Tensor.fromFloats(new float[]{2f, 5f}, new long[]{1, 1, 2, 1});

            Map<String, Tensor> outputs = session.run(Map.of(
                    "input_ids", Tensor.fromLongs(new long[]{7}, new long[]{1, 1}),
                    "past_key_values.0.decoder.key", seen, "past_key_values.0.decoder.value", seen,
                    "past_key_values.0.encoder.key", stride, "past_key_values.0.encoder.value", stride));

            // (7 + 3) mod 8 = 2, with the three tokens now cached as its logit
            assertThat(outputs).containsOnlyKeys("logits", "present.0.decoder.key", "present.0.decoder.value");
            assertThat(outputs.get("logits").toFloats()).containsExactly(0f, 0f, 3f, 0f, 0f, 0f, 0f, 0f);
            assertThat(outputs.get("present.0.decoder.key").shape()).containsExactly(1, 1, 3, 1);
            assertThat(outputs.get("present.0.decoder.key").toFloats()).containsExactly(2f, 5f, 7f);
        }
    }

    @Test
    void decisionGliclassScoresEachLabelMarker() {
        try (InferenceSession session = open("decision-gliclass")) {
            assertTokenInputs(session, "input_ids", "attention_mask");

            long[] ids = {1, 5, 8, 5, 11, 6, 9, 2};
            long[] mask = {1, 1, 1, 1, 1, 1, 1, 1};
            Map<String, Tensor> outputs = session.run(tokens(ids, mask, null));

            assertThat(outputs).containsOnlyKeys("logits");
            assertThat(outputs.get("logits").shape()).containsExactly(1, 2);
            assertThat(outputs.get("logits").toFloats())
                    .containsExactly(new float[]{0.808f, 1.108f}, org.assertj.core.api.Assertions.within(1e-5f));
        }
    }

    private InferenceSession open(String fixture) {
        return InferenceSession.create(TestModels.install(dir, fixture, fixture + ".onnx"));
    }

    private static void assertTokenInputs(InferenceSession session, String... names) {
        for (String name : names) {
            assertThat(session.inputShape(name)).as(name).containsExactly(-1, -1);
            assertThat(session.inputType(name)).as(name).isEqualTo(TensorType.LONG);
        }
    }

    private static Map<String, Tensor> tokens(long[] ids, long[] mask, long[] types) {
        long[] shape = {1, ids.length};
        Map<String, Tensor> inputs = new LinkedHashMap<>();
        inputs.put("input_ids", Tensor.fromLongs(ids, shape));
        inputs.put("attention_mask", Tensor.fromLongs(mask, shape));
        if (types != null) {
            inputs.put("token_type_ids", Tensor.fromLongs(types, shape));
        }
        return inputs;
    }

    private static Tensor sam2Pixels() {
        int plane = 1024 * 1024;
        float[] pixels = new float[3 * plane];
        Arrays.fill(pixels, 0, plane, 1f);
        Arrays.fill(pixels, plane, 2 * plane, 2f);
        Arrays.fill(pixels, 2 * plane, 3 * plane, 3f);
        return Tensor.fromFloats(pixels, new long[]{1, 3, 1024, 1024});
    }

    private static Map<String, Tensor> sam2DecoderInputs() {
        Map<String, Tensor> inputs = new HashMap<>();
        for (int i = 0; i < 3; i++) {
            inputs.put("image_embeddings." + i, Tensor.fromFloats(new float[]{1, 2, 3}, new long[]{1, 3, 1, 1}));
        }
        inputs.put("input_points", Tensor.fromFloats(new float[]{100, 200}, new long[]{1, 1, 1, 2}));
        inputs.put("input_labels", Tensor.fromLongs(new long[]{1}, new long[]{1, 1, 1}));
        inputs.put("input_boxes", Tensor.fromFloats(new float[]{0, 0, 512, 512}, new long[]{1, 1, 4}));
        return inputs;
    }

    private static Tensor zeros(long... shape) {
        long size = 1;
        for (long dim : shape) {
            size *= dim;
        }
        return Tensor.fromFloats(new float[(int) size], shape);
    }

    private static float sum(float[] values) {
        float total = 0;
        for (float value : values) {
            total += value;
        }
        return total;
    }
}
