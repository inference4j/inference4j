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

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxModelMetadata;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.exception.TensorConversionException;
import io.github.inference4j.model.ModelRevision;
import io.github.inference4j.model.ResolvedModel;
import io.github.inference4j.session.SessionConfigurer;
import io.github.inference4j.session.SessionOptions;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.ShortBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * Manages an ONNX Runtime session for running model inference.
 *
 * <p>This is the primary entry point for loading an ONNX model and executing
 * inference. It wraps the ONNX Runtime C++ API, converting between
 * inference4j {@link Tensor} objects and native ONNX tensors.
 *
 * <p>Sessions are expensive to create (they load and optimize the model graph)
 * but cheap to call repeatedly. Create one session and reuse it across requests.
 *
 * <p>Thread-safe: {@link #run} and {@link #runNative} can be called from several threads at once.
 * {@link #close()} waits for runs in progress, and later runs fail with {@link IllegalStateException}.
 *
 * <p>Example usage:
 * <pre>{@code
 * try (InferenceSession session = InferenceSession.create(Path.of("model.onnx"))) {
 *     Map<String, Tensor> inputs = Map.of("input", Tensor.fromFloats(data, shape));
 *     Map<String, Tensor> outputs = session.run(inputs);
 *     float[] result = outputs.get("output").toFloats();
 * }
 * }</pre>
 *
 * @see Tensor
 * @see SessionOptions
 */
public class InferenceSession implements AutoCloseable {

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final DirectBufferPool bufferPool;
    // Runs hold the read lock, so they proceed in parallel; close() takes the write lock and waits for them
    private final ReentrantReadWriteLock closeLock = new ReentrantReadWriteLock();
    private volatile boolean closed;
    private volatile ModelMetadata metadata;
    /** Keeps the model's cached files on disk while the session is open; {@code null} when loaded from a path. */
    private volatile ResolvedModel model;

    private InferenceSession(OrtEnvironment environment, OrtSession session) {
        this.environment = environment;
        this.session = session;
        this.bufferPool = new DirectBufferPool();
    }

    /**
     * Creates a session from an ONNX model file with default options.
     *
     * @param modelPath path to the {@code .onnx} model file
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     */
    public static InferenceSession create(Path modelPath) {
        return create(modelPath, SessionOptions.defaults());
    }

    /**
     * Creates a session from an ONNX model file with a configurer for custom options.
     *
     * <p>Applies default options first (all graph optimizations; thread counts left to ONNX Runtime, see
     * {@link SessionOptions}), then invokes the configurer to customize further (e.g., thread counts or
     * GPU execution providers).
     *
     * @param modelPath  path to the {@code .onnx} model file
     * @param configurer callback to customize session options
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     * @see SessionConfigurer
     */
    public static InferenceSession create(Path modelPath, SessionConfigurer configurer) {
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                // Thread counts stay at ONNX Runtime's defaults; see SessionOptions
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                configurer.configure(opts);
                OrtSession session = env.createSession(modelPath.toString(), opts);
                return new InferenceSession(env, session);
            }
        } catch (OrtException e) {
            throw new ModelLoadException(
                    "Failed to load model from " + modelPath + ": " + e.getMessage(), e);
        }
    }

    /**
     * Creates a session from an ONNX model file with custom options.
     *
     * @param modelPath path to the {@code .onnx} model file
     * @param options   session configuration (thread counts, optimization level)
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     */
    public static InferenceSession create(Path modelPath, SessionOptions options) {
        try {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions ortOptions = options.toOrtOptions()) {
                OrtSession session = env.createSession(modelPath.toString(), ortOptions);
                return new InferenceSession(env, session);
            }
        } catch (OrtException e) {
            throw new ModelLoadException(
                    "Failed to load model from " + modelPath + ": " + e.getMessage(), e);
        }
    }

    /**
     * Creates a session from a file of a resolved model, with default options. The session
     * {@linkplain ResolvedModel#retain() retains} the model until it is closed, so a cache keeps the model's
     * files (such as external weights read while the session runs) even after {@code model} is closed.
     *
     * @param model    the resolved model directory
     * @param fileName the {@code .onnx} file, relative to the model directory
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     * @throws IllegalStateException if {@code model} was closed
     */
    public static InferenceSession create(ResolvedModel model, String fileName) {
        return create(model, fileName, SessionOptions.defaults());
    }

    /**
     * Creates a session from a file of a resolved model, with a configurer for custom options, retaining the
     * model like {@link #create(ResolvedModel, String)}.
     *
     * @param model      the resolved model directory
     * @param fileName   the {@code .onnx} file, relative to the model directory
     * @param configurer callback to customize session options
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     * @throws IllegalStateException if {@code model} was closed
     */
    public static InferenceSession create(ResolvedModel model, String fileName, SessionConfigurer configurer) {
        ResolvedModel retained = model.retain();
        try {
            InferenceSession session = create(retained.file(fileName), configurer);
            session.model = retained;
            return session;
        } catch (RuntimeException e) {
            retained.close();
            throw e;
        }
    }

    /**
     * Creates a session from a file of a resolved model, with custom options, retaining the model like
     * {@link #create(ResolvedModel, String)}.
     *
     * @param model    the resolved model directory
     * @param fileName the {@code .onnx} file, relative to the model directory
     * @param options  session configuration (thread counts, optimization level)
     * @return a new session ready for inference
     * @throws io.github.inference4j.exception.ModelLoadException if the model cannot be loaded
     * @throws IllegalStateException if {@code model} was closed
     */
    public static InferenceSession create(ResolvedModel model, String fileName, SessionOptions options) {
        ResolvedModel retained = model.retain();
        try {
            InferenceSession session = create(retained.file(fileName), options);
            session.model = retained;
            return session;
        } catch (RuntimeException e) {
            retained.close();
            throw e;
        }
    }

    /**
     * The cached revision the model was loaded from: present when the session was created from a
     * {@link ResolvedModel} that a cache manages, such as one from
     * {@link io.github.inference4j.model.HuggingFaceModelSource}.
     */
    public Optional<ModelRevision> modelRevision() {
        ResolvedModel loaded = model;
        return loaded != null ? loaded.revision() : Optional.empty();
    }

    /**
     * Returns the names of all input tensors expected by the model.
     *
     * @return set of input tensor names
     */
    public Set<String> inputNames() {
        return session.getInputNames();
    }

    /**
     * Returns the shape of the named input tensor as defined in the model.
     *
     * <p>Dynamic dimensions are represented as {@code -1}.
     *
     * @param name the input tensor name
     * @return the tensor shape (e.g., {@code [1, 3, 224, 224]} for a batch-1 RGB image)
     * @throws InferenceException if the input name is not found
     */
    public long[] inputShape(String name) {
        try {
            NodeInfo info = session.getInputInfo().get(name);
            if (info == null) {
                throw new InferenceException("Unknown input: " + name);
            }
            return ((TensorInfo) info.getInfo()).getShape();
        } catch (OrtException e) {
            throw new InferenceException("Failed to get input shape: " + e.getMessage(), e);
        }
    }

    /**
     * Returns the element type of the named input tensor as defined in the model.
     *
     * @param name the input tensor name
     * @return the tensor type
     * @throws InferenceException if the input name is not found
     */
    public TensorType inputType(String name) {
        try {
            NodeInfo info = session.getInputInfo().get(name);
            if (info == null) {
                throw new InferenceException("Unknown input: " + name);
            }
            return tensorType(name, ((TensorInfo) info.getInfo()).type);
        } catch (OrtException e) {
            throw new InferenceException("Failed to get input type: " + e.getMessage(), e);
        }
    }

    /**
     * Returns the element type of the named output tensor as defined in the model.
     *
     * @param name the output tensor name
     * @return the tensor type
     * @throws InferenceException if the output name is not found
     */
    public TensorType outputType(String name) {
        try {
            NodeInfo info = session.getOutputInfo().get(name);
            if (info == null) {
                throw new InferenceException("Unknown output: " + name);
            }
            return tensorType(name, ((TensorInfo) info.getInfo()).type);
        } catch (OrtException e) {
            throw new InferenceException("Failed to get output type: " + e.getMessage(), e);
        }
    }

    private static TensorType tensorType(String name, OnnxJavaType javaType) {
        return switch (javaType) {
            case FLOAT -> TensorType.FLOAT;
            case FLOAT16, BFLOAT16 -> TensorType.FLOAT16;
            case INT64 -> TensorType.LONG;
            case INT32 -> TensorType.INT;
            case INT8, UINT8 -> TensorType.BYTE;
            case BOOL -> TensorType.BOOL;
            case DOUBLE -> TensorType.DOUBLE;
            case STRING -> TensorType.STRING;
            default -> throw new InferenceException("Unsupported tensor type for '" + name + "': " + javaType);
        };
    }

    /**
     * Returns metadata embedded in the ONNX model file.
     *
     * <p>The result is computed lazily on first call and cached for subsequent calls.
     *
     * @return the model metadata
     * @throws InferenceException if the metadata cannot be read
     * @throws IllegalStateException if the session was closed before the metadata was first read
     */
    public ModelMetadata metadata() {
        if (metadata != null) {
            return metadata;
        }
        closeLock.readLock().lock();
        try {
            ensureOpen();
            try {
                OnnxModelMetadata ortMeta = session.getMetadata();
                metadata = new ModelMetadata(
                        ortMeta.getProducerName(),
                        ortMeta.getGraphName(),
                        ortMeta.getDescription(),
                        ortMeta.getVersion(),
                        ortMeta.getCustomMetadata()
                );
            } catch (OrtException e) {
                throw new InferenceException(
                        "Failed to read model metadata: " + e.getMessage(), e);
            }
            return metadata;
        } finally {
            closeLock.readLock().unlock();
        }
    }

    /**
     * Runs inference with the given input tensors and returns the model outputs.
     *
     * @param inputs map of input name to tensor (must match the model's expected inputs)
     * @return map of output name to tensor, in model-defined order
     * @throws InferenceException if inference fails
     * @throws io.github.inference4j.exception.TensorConversionException if a tensor type is unsupported
     */
    public Map<String, Tensor> run(Map<String, Tensor> inputs) {
        return run(inputs, null);
    }

    /**
     * Runs inference and returns only the named outputs.
     *
     * <p>ONNX Runtime computes only what those outputs depend on, and only they are copied into
     * Java memory. Use this to skip large outputs a caller does not need, such as the logits for
     * every prompt position when only the model's key/value cache is wanted.
     *
     * @param inputs      map of input name to tensor (must match the model's expected inputs)
     * @param outputNames the outputs to compute; each must be a model output
     * @return map of output name to tensor, for the requested outputs
     * @throws InferenceException if inference fails or an output name is unknown
     */
    public Map<String, Tensor> run(Map<String, Tensor> inputs, Set<String> outputNames) {
        closeLock.readLock().lock();
        try {
            ensureOpen();
            return runOpen(inputs, outputNames);
        } finally {
            closeLock.readLock().unlock();
        }
    }

    private Map<String, Tensor> runOpen(Map<String, Tensor> inputs, Set<String> outputNames) {
        Map<String, OnnxTensor> onnxInputs = new HashMap<>();
        List<ByteBuffer> leasedBuffers = new ArrayList<>();
        try {
            for (var entry : inputs.entrySet()) {
                onnxInputs.put(entry.getKey(), toOnnxTensor(entry.getValue(), leasedBuffers));
            }

            try (OrtSession.Result result = outputNames == null
                    ? session.run(onnxInputs)
                    : session.run(onnxInputs, outputNames)) {
                Map<String, Tensor> outputs = new LinkedHashMap<>();
                for (Map.Entry<String, OnnxValue> entry : result) {
                    if (entry.getValue() instanceof OnnxTensor onnxTensor) {
                        outputs.put(entry.getKey(), fromOnnxTensor(onnxTensor));
                    }
                }
                return outputs;
            }
        } catch (OrtException e) {
            throw new InferenceException("Inference failed: " + e.getMessage(), e);
        } finally {
            onnxInputs.values().forEach(OnnxTensor::close);
            for (ByteBuffer bb : leasedBuffers) {
                bufferPool.returnBuffer(bb);
            }
        }
    }

    /**
     * Runs inference keeping the outputs in ONNX Runtime memory instead of copying them into Java.
     *
     * <p>Use this when outputs feed the next run, as a language model's key/value cache does from one
     * generated token to the next: pass them back as {@code nativeInputs} and they never cross into Java.
     * Copy out only what Java needs with {@link NativeTensors#copy(String)}. The caller owns the result
     * and must {@link NativeTensors#close() close} it to free the memory.
     *
     * @param inputs       inputs held in Java, copied into ONNX Runtime for this run
     * @param nativeInputs inputs already in ONNX Runtime memory, e.g. outputs of an earlier run
     * @param outputNames  the outputs to compute, or {@code null} for all; outputs not requested are
     *                     not computed at all
     * @return the outputs, still in ONNX Runtime memory
     * @throws InferenceException if inference fails or {@code nativeInputs} was closed
     */
    public NativeTensors runNative(Map<String, Tensor> inputs, NativeTensors nativeInputs, Set<String> outputNames) {
        return runNative(inputs, outputNames, nativeInputs);
    }

    /**
     * Runs inference keeping the outputs in ONNX Runtime memory, taking native inputs from several runs.
     *
     * <p>Use this when one run needs native data produced by different earlier runs, as an encoder-decoder
     * step does with its self-attention cache (from the previous step) and its cross-attention cache
     * (computed once from the encoder output). Each of {@code nativeInputs} keeps its own ownership; this
     * run does not close any of them.
     *
     * @param inputs       inputs held in Java, copied into ONNX Runtime for this run
     * @param outputNames  the outputs to compute, or {@code null} for all; outputs not requested are
     *                     not computed at all
     * @param nativeInputs inputs already in ONNX Runtime memory, e.g. outputs of earlier runs
     * @return the outputs, still in ONNX Runtime memory
     * @throws InferenceException if inference fails, any of {@code nativeInputs} was closed, or two inputs
     *                            share a name
     */
    public NativeTensors runNative(Map<String, Tensor> inputs, Set<String> outputNames, NativeTensors... nativeInputs) {
        closeLock.readLock().lock();
        try {
            ensureOpen();
            return runNativeOpen(inputs, outputNames, nativeInputs);
        } finally {
            closeLock.readLock().unlock();
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("The inference session was closed");
        }
    }

    private NativeTensors runNativeOpen(Map<String, Tensor> inputs, Set<String> outputNames,
                                        NativeTensors... nativeInputs) {
        Map<String, OnnxTensor> converted = new HashMap<>();
        List<ByteBuffer> leasedBuffers = new ArrayList<>();
        try {
            for (var entry : inputs.entrySet()) {
                converted.put(entry.getKey(), toOnnxTensor(entry.getValue(), leasedBuffers));
            }
            Map<String, OnnxTensor> allInputs = new HashMap<>(converted);
            for (NativeTensors nativeInput : nativeInputs) {
                for (var entry : nativeInput.tensors().entrySet()) {
                    if (allInputs.putIfAbsent(entry.getKey(), entry.getValue()) != null) {
                        throw new InferenceException("Input '" + entry.getKey() + "' was given more than once");
                    }
                }
            }

            OrtSession.Result result = outputNames == null
                    ? session.run(allInputs)
                    : session.run(allInputs, outputNames);
            Map<String, OnnxTensor> outputs = new LinkedHashMap<>();
            for (Map.Entry<String, OnnxValue> entry : result) {
                if (entry.getValue() instanceof OnnxTensor onnxTensor) {
                    outputs.put(entry.getKey(), onnxTensor);
                }
            }
            return new NativeTensors(new NativeTensors.Owner(result), outputs);
        } catch (OrtException e) {
            throw new InferenceException("Inference failed: " + e.getMessage(), e);
        } finally {
            converted.values().forEach(OnnxTensor::close);
            for (ByteBuffer bb : leasedBuffers) {
                bufferPool.returnBuffer(bb);
            }
        }
    }

    private OnnxTensor toOnnxTensor(Tensor tensor, List<ByteBuffer> leasedBuffers)
            throws OrtException {
        return switch (tensor.type()) {
            case FLOAT -> {
                float[] data = (float[]) tensor.rawData();
                ByteBuffer bb = bufferPool.lease(data.length * Float.BYTES);
                leasedBuffers.add(bb);
                FloatBuffer fb = bb.asFloatBuffer();
                fb.put(data);
                fb.flip();
                yield OnnxTensor.createTensor(environment, fb, tensor.shape());
            }
            case FLOAT16 -> {
                short[] data = (short[]) tensor.rawData();
                ByteBuffer bb = bufferPool.lease(data.length * Short.BYTES);
                leasedBuffers.add(bb);
                ShortBuffer sb = bb.asShortBuffer();
                sb.put(data);
                sb.flip();
                yield OnnxTensor.createTensor(environment, sb, tensor.shape(),
                        OnnxJavaType.FLOAT16);
            }
            case LONG -> {
                long[] data = (long[]) tensor.rawData();
                ByteBuffer bb = bufferPool.lease(data.length * Long.BYTES);
                leasedBuffers.add(bb);
                LongBuffer lb = bb.asLongBuffer();
                lb.put(data);
                lb.flip();
                yield OnnxTensor.createTensor(environment, lb, tensor.shape());
            }
            case STRING -> OnnxTensor.createTensor(environment,
                    (String[]) tensor.rawData(), tensor.shape());
            case BOOL -> {
                boolean[] data = (boolean[]) tensor.rawData();
                ByteBuffer bb = bufferPool.lease(data.length);
                leasedBuffers.add(bb);
                for (boolean value : data) {
                    bb.put(value ? (byte) 1 : (byte) 0);
                }
                bb.flip();
                yield OnnxTensor.createTensor(environment, bb, tensor.shape(), OnnxJavaType.BOOL);
            }
            default -> throw new TensorConversionException(
                    "Unsupported tensor type for ONNX conversion: " + tensor.type());
        };
    }

    static Tensor fromOnnxTensor(OnnxTensor onnxTensor) {
        TensorInfo info = onnxTensor.getInfo();
        long[] shape = info.getShape();

        return switch (info.type) {
            case FLOAT -> {
                FloatBuffer buffer = onnxTensor.getFloatBuffer();
                float[] data = new float[buffer.remaining()];
                buffer.get(data);
                yield Tensor.wrapOwnedFloats(data, shape);
            }
            case FLOAT16, BFLOAT16 -> {
                ShortBuffer buffer = onnxTensor.getShortBuffer();
                short[] data = new short[buffer.remaining()];
                buffer.get(data);
                yield Tensor.wrapOwnedFloat16(data, shape);
            }
            case INT64 -> {
                LongBuffer buffer = onnxTensor.getLongBuffer();
                long[] data = new long[buffer.remaining()];
                buffer.get(data);
                yield Tensor.wrapOwnedLongs(data, shape);
            }
            case BOOL -> {
                ByteBuffer buffer = onnxTensor.getByteBuffer();
                boolean[] data = new boolean[buffer.remaining()];
                for (int i = 0; i < data.length; i++) {
                    data[i] = buffer.get() != 0;
                }
                yield Tensor.wrapOwnedBooleans(data, shape);
            }
            case STRING -> {
                try {
                    String[] data = (String[]) onnxTensor.getValue();
                    yield Tensor.wrapOwnedStrings(data, shape);
                } catch (OrtException e) {
                    throw new TensorConversionException("Failed to read STRING tensor: " + e.getMessage(), e);
                }
            }
            default -> throw new TensorConversionException("Unsupported ONNX tensor type: " + info.type);
        };
    }

    /**
     * Closes the session and frees its native memory. Waits for runs already in progress to finish;
     * later calls to {@link #run} or {@link #runNative} throw {@link IllegalStateException}. Releases the
     * {@link ResolvedModel} the session was created from, if any. Closing twice does nothing.
     */
    @Override
    public void close() {
        closeLock.writeLock().lock();
        try {
            if (closed) {
                return;
            }
            closed = true;
            try {
                session.close();
            } catch (OrtException e) {
                // Silently ignore close errors
            }
            bufferPool.clear();
            ResolvedModel loaded = model;
            if (loaded != null) {
                loaded.close();
            }
        } finally {
            closeLock.writeLock().unlock();
        }
    }
}
