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

import io.micronaut.context.annotation.Context;

/**
 * Applies {@code inference4j.native-library-path} to {@code onnxruntime.native.path} eagerly during context startup
 * so it takes effect before ONNX Runtime extracts native libraries. Existing system properties are preserved.
 *
 * <p>This covers lazy task access and {@code StartupEvent} warmup. If an application defines its own
 * {@link Context} bean that injects an inference4j task directly, pass {@code -Donnxruntime.native.path=...} on the
 * JVM command line (or inject this initializer) to guarantee ordering.
 */
@Context
public class Inference4jNativeLibraryInitializer {

    static final String ORT_NATIVE_PATH_PROPERTY = "onnxruntime.native.path";

    public Inference4jNativeLibraryInitializer(Inference4jProperties properties) {
        Path path = properties.getNativeLibraryPath();
        if (path != null && !path.toString().isBlank() && System.getProperty(ORT_NATIVE_PATH_PROPERTY) == null) {
            System.setProperty(ORT_NATIVE_PATH_PROPERTY, path.toAbsolutePath().toString());
        }
    }
}
