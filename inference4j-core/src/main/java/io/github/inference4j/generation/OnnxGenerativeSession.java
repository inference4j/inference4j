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

package io.github.inference4j.generation;

import io.github.inference4j.InferenceSession;
import io.github.inference4j.NativeTensors;
import io.github.inference4j.Tensor;
import io.github.inference4j.TensorType;

import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * A decoder-only {@link GenerativeSession} that keeps its KV cache in ONNX Runtime memory between steps.
 *
 * <p>Not thread-safe: the session holds one KV cache, so use it from one thread at a time.
 * {@link GenerationEngine} serializes its calls for you.
 */
public class OnnxGenerativeSession implements GenerativeSession {

    private final InferenceSession session;
    private final Map<String, Tensor> cache;
    private final int numLayers;
    private final int numHeads;
    private final int headDim;
    private final TensorType kvCacheType;
    private final boolean hasPositionIds;
    private final Set<String> cacheOutputNames;
    // The key/value cache stays in ONNX Runtime memory between steps when the model's present.* outputs
    // have the same type as its past_key_values.* inputs; otherwise it is copied to Java and cast.
    private final boolean nativeCache;
    private NativeTensors nativeKv = NativeTensors.empty();
    private int sequenceLength;

    public OnnxGenerativeSession(InferenceSession session) {
        this.session = session;
        this.cache = new LinkedHashMap<>();
        long[] cacheShape = this.session.inputShape("past_key_values.0.key");
        this.numHeads = (int) cacheShape[1];
        this.headDim = (int) cacheShape[3];
        this.numLayers = (int) session.inputNames().stream()
            .filter(n -> n.startsWith("past_key_values") && n.endsWith(".key"))
            .count();
        this.kvCacheType = session.inputType("past_key_values.0.key");
        this.hasPositionIds = session.inputNames().contains("position_ids");
        Set<String> presentNames = new HashSet<>();
        for (int i = 0; i < this.numLayers; i++) {
            presentNames.add("present." + i + ".key");
            presentNames.add("present." + i + ".value");
        }
        this.cacheOutputNames = Set.copyOf(presentNames);
        this.nativeCache = cacheOutputNames.stream().allMatch(name -> outputHasType(name, kvCacheType));
    }

    private boolean outputHasType(String name, TensorType type) {
        try {
            return session.outputType(name) == type;
        } catch (RuntimeException e) {
            return false;
        }
    }

    /**
     * Processes the prompt and returns the logits for its last position.
     *
     * <p>The model returns logits for every prompt position, {@code [promptLength × vocabSize]}
     * floats, but generation needs only the last row. So all tokens but the last are run for their
     * key/value cache alone, without requesting the logits, and the last token is then processed
     * as a regular one-step {@link #decode(long)}. Memory therefore no longer grows with prompt
     * length times vocabulary size.
     */
    @Override
    public ForwardResult prefill(long[] tokenIds) {
        if (tokenIds.length > 1) {
            int prefixLen = tokenIds.length - 1;
            Map<String, Tensor> inputs = prefillInputs(tokenIds, prefixLen);
            if (nativeCache) {
                keepNativeCache(session.runNative(inputs, NativeTensors.empty(), cacheOutputNames));
            } else {
                updateCache(session.run(inputs, cacheOutputNames));
            }
            this.sequenceLength = prefixLen;
            return decode(tokenIds[tokenIds.length - 1]);
        }
        this.sequenceLength = tokenIds.length;
        if (nativeCache) {
            NativeTensors step = session.runNative(prefillInputs(tokenIds, tokenIds.length), NativeTensors.empty(), null);
            float[] logits = lastLogits(step);
            keepNativeCache(step);
            return new ForwardResult(logits);
        }
        Map<String, Tensor> outputs = session.run(prefillInputs(tokenIds, tokenIds.length));
        var logitsOutput = outputs.get("logits").slice(0, 0).slice(0, -1).toFloats();
        updateCache(outputs);
        return new ForwardResult(logitsOutput);
    }

    private Map<String, Tensor> prefillInputs(long[] tokenIds, int length) {
        Map<String, Tensor> inputs = new LinkedHashMap<>();
        inputs.put("input_ids", Tensor.fromLongs(tokenIds, 0, length, new long[]{1, length}));
        inputs.put("attention_mask", Tensor.fromLongs(ones(length), new long[]{1, length}));
        if (hasPositionIds) {
            long[] positionIds = new long[length];
            for (int i = 0; i < length; i++) {
                positionIds[i] = i;
            }
            inputs.put("position_ids", Tensor.fromLongs(positionIds, new long[]{1, length}));
        }
        preFillCache(inputs);
        return inputs;
    }

    @Override
    public ForwardResult decode(long tokenId) {
        Map<String, Tensor> inputs = new LinkedHashMap<>();
        inputs.put("input_ids", Tensor.fromLongs(new long[]{tokenId}, new long[]{1, 1}));
        inputs.put("attention_mask", Tensor.fromLongs(ones(sequenceLength + 1), new long[]{1, sequenceLength + 1}));
        if (hasPositionIds) {
            inputs.put("position_ids", Tensor.fromLongs(new long[]{sequenceLength}, new long[]{1, 1}));
        }
        if (nativeCache) {
            NativeTensors step = session.runNative(inputs, nativeKv, null);
            float[] logits = lastLogits(step);
            keepNativeCache(step);
            this.sequenceLength++;
            return new ForwardResult(logits);
        }
        inputs.putAll(this.cache);
        Map<String, Tensor> outputs = session.run(inputs);
        var logitsOutput = outputs.get("logits").slice(0, 0).slice(0, -1).toFloats();
        updateCache(outputs);
        this.sequenceLength++;
        return new ForwardResult(logitsOutput);
    }

    @Override
    public int cacheSequenceLength() {
        return this.sequenceLength;
    }

    @Override
    public void resetCache() {
        this.nativeKv.close();
        this.nativeKv = NativeTensors.empty();
        this.cache.clear();
        this.sequenceLength = 0;
    }

    @Override
    public void close() {
        this.nativeKv.close();
        this.session.close();
    }

    /** The logits of the step's last position: the only output copied into Java. */
    private static float[] lastLogits(NativeTensors step) {
        return step.copy("logits").slice(0, 0).slice(0, -1).toFloats();
    }

    /**
     * Keeps a step's present.* outputs, in ONNX Runtime memory, as the next step's past_key_values.*
     * inputs, and frees the previous step's cache. Read everything else from the step (the logits)
     * before calling this: the kept view shares the step's memory.
     */
    private void keepNativeCache(NativeTensors step) {
        NativeTensors previous = this.nativeKv;
        this.nativeKv = step.select(cacheOutputNames).rename(name -> name.replace("present.", "past_key_values."));
        previous.close();
    }

    private long[] ones(int length) {
        long[] ones = new long[length];
        Arrays.fill(ones, 1L);
        return ones;
    }

    private void updateCache(Map<String, Tensor> outputs) {
        for (int i = 0; i < this.numLayers; i++) {
            cache.put("past_key_values." + i + ".key",   castToKvType(outputs.get("present." + i + ".key")));
            cache.put("past_key_values." + i + ".value", castToKvType(outputs.get("present." + i + ".value")));
        }
    }

    private Tensor castToKvType(Tensor tensor) {
        if (kvCacheType == TensorType.FLOAT16 && tensor.type() == TensorType.FLOAT) {
            return tensor.castToFloat16();
        }
        return tensor;
    }

    private void preFillCache(Map<String, Tensor> inputs) {
        long[] emptyShape = {1, this.numHeads, 0, this.headDim};
        Tensor empty = kvCacheType == TensorType.FLOAT16
                ? Tensor.fromFloat16(new short[0], emptyShape)
                : Tensor.fromFloats(new float[0], emptyShape);
        for (int i = 0; i < this.numLayers; i++) {
            inputs.put("past_key_values." + i + ".key", empty);
            inputs.put("past_key_values." + i + ".value", empty);
        }
    }
}
