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

package io.github.inference4j.session;

import ai.onnxruntime.OrtSession;

/**
 * ONNX Runtime thread settings for an {@link io.github.inference4j.InferenceSession}.
 *
 * <p>By default both thread counts are left to ONNX Runtime ({@code 0}). Its intra-op default is the number of
 * physical cores it detects, which is faster than one thread per logical processor: hyperthreads and the efficiency
 * cores of hybrid CPUs slow most models down. The inter-op count only matters for parallel graph execution, which
 * inference4j sessions do not use.
 *
 * <pre>{@code
 * SessionOptions options = SessionOptions.builder()
 *         .intraOpNumThreads(4)
 *         .build();
 * }</pre>
 */
public class SessionOptions {

    /** Thread count that leaves the choice to ONNX Runtime. */
    public static final int RUNTIME_DEFAULT = 0;

    private final int intraOpNumThreads;
    private final int interOpNumThreads;

    private SessionOptions(Builder builder) {
        this.intraOpNumThreads = builder.intraOpNumThreads;
        this.interOpNumThreads = builder.interOpNumThreads;
    }

    /**
     * Options with both thread counts left to ONNX Runtime.
     *
     * @return the default options
     */
    public static SessionOptions defaults() {
        return new Builder().build();
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * Threads used inside one operator, or {@link #RUNTIME_DEFAULT}.
     *
     * @return the intra-op thread count
     */
    public int intraOpNumThreads() {
        return intraOpNumThreads;
    }

    /**
     * Threads used to run independent operators in parallel, or {@link #RUNTIME_DEFAULT}.
     *
     * @return the inter-op thread count
     */
    public int interOpNumThreads() {
        return interOpNumThreads;
    }

    public OrtSession.SessionOptions toOrtOptions() throws ai.onnxruntime.OrtException {
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        if (intraOpNumThreads != RUNTIME_DEFAULT) {
            opts.setIntraOpNumThreads(intraOpNumThreads);
        }
        if (interOpNumThreads != RUNTIME_DEFAULT) {
            opts.setInterOpNumThreads(interOpNumThreads);
        }
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        return opts;
    }

    public static class Builder {
        private int intraOpNumThreads = RUNTIME_DEFAULT;
        private int interOpNumThreads = RUNTIME_DEFAULT;

        /**
         * Sets the threads used inside one operator. {@link #RUNTIME_DEFAULT} (the default) lets ONNX Runtime choose.
         *
         * @param threads the thread count, zero or more
         * @return this builder
         */
        public Builder intraOpNumThreads(int threads) {
            this.intraOpNumThreads = requireNonNegative(threads, "intraOpNumThreads");
            return this;
        }

        /**
         * Sets the threads used to run independent operators in parallel. {@link #RUNTIME_DEFAULT} (the default)
         * lets ONNX Runtime choose.
         *
         * @param threads the thread count, zero or more
         * @return this builder
         */
        public Builder interOpNumThreads(int threads) {
            this.interOpNumThreads = requireNonNegative(threads, "interOpNumThreads");
            return this;
        }

        public SessionOptions build() {
            return new SessionOptions(this);
        }

        private static int requireNonNegative(int threads, String name) {
            if (threads < 0) {
                throw new IllegalArgumentException(name + " must be zero (ONNX Runtime default) or more, got " + threads);
            }
            return threads;
        }
    }
}
