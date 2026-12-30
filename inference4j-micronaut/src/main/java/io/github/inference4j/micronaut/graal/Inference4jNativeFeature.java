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
package io.github.inference4j.micronaut.graal;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

import org.graalvm.nativeimage.Platform;
import org.graalvm.nativeimage.hosted.Feature;
import org.graalvm.nativeimage.hosted.RuntimeClassInitialization;
import org.graalvm.nativeimage.hosted.RuntimeJNIAccess;
import org.graalvm.nativeimage.hosted.RuntimeResourceAccess;

/**
 * GraalVM / Mandrel Native Image {@link Feature} for {@code inference4j-micronaut}.
 *
 * <p>Registered automatically via
 * {@code META-INF/native-image/io.github.inference4j/inference4j-micronaut/native-image.properties}.
 * Intentionally avoids compile-time imports of optional modules ({@code inference4j-genai}) and
 * {@code ai.onnxruntime.*} so applications stay modular.
 */
public final class Inference4jNativeFeature implements Feature {

    static final String PLATFORM_PROPERTY = "inference4j.native.platform";
    static final String ALLOW_GENAI_PROPERTY = "inference4j.native.allow-genai";
    static final Pattern PLATFORM_PATTERN = Pattern.compile("^[a-z0-9_-]+$");

    static final List<String> RUNTIME_INIT_TARGETS = List.of(
            "ai.onnxruntime",
            "io.github.inference4j.vision",
            "io.github.inference4j.preprocessing.image",
            "io.github.inference4j.multimodal",
            "io.github.inference4j.model.HuggingFaceModelSource");

    static final List<String> ORT_JNI_TYPES = List.of(
            "ai.onnxruntime.OrtException",
            "ai.onnxruntime.TensorInfo",
            "ai.onnxruntime.MapInfo",
            "ai.onnxruntime.SequenceInfo",
            "ai.onnxruntime.NodeInfo",
            "ai.onnxruntime.ValueInfo",
            "ai.onnxruntime.OnnxValue",
            "[Lai.onnxruntime.OnnxValue;",
            "ai.onnxruntime.OnnxTensor",
            "ai.onnxruntime.OnnxSparseTensor",
            "ai.onnxruntime.OnnxMap",
            "ai.onnxruntime.OnnxSequence",
            "ai.onnxruntime.OnnxModelMetadata",
            "ai.onnxruntime.OrtSession$SessionOptions$EpContextDataReadCallback",
            "ai.onnxruntime.OrtSession$SessionOptions$EpContextDataReadCallbackRegistration",
            "ai.onnxruntime.OrtModelCompilationOptions$EpContextDataWriteCallback",
            "java.lang.String",
            "[Ljava.lang.String;");

    static final List<String> VISION_LABEL_RESOURCES = List.of(
            "imagenet-labels.txt",
            "coco-labels.txt");

    static final String DASHBOARD_STATIC_PREFIX = "io/github/inference4j/dashboard/static/";

    static final List<String> DASHBOARD_ASSETS = List.of(
            "index.html",
            "dashboard.css",
            "dashboard.js",
            "vendor/alpine-3.17.5.min.js",
            "vendor/chartist-1.5.0.css",
            "vendor/chartist-1.5.0.min.js",
            "vendor/THIRD-PARTY-LICENSES.txt");

    static final String ORT_CLASS = "ai.onnxruntime.OnnxRuntime";
    static final String LABELS_CLASS = "io.github.inference4j.preprocessing.image.Labels";
    static final String DASHBOARD_CONTROLLER_CLASS =
            "io.github.inference4j.micronaut.Inference4jDashboardController";
    static final String MODEL_CACHE_SERVICE_CLASS = "io.github.inference4j.dashboard.ModelCacheService";
    static final List<String> GENAI_TASK_CLASSES = List.of(
            "io.github.inference4j.genai.nlp.TextGenerator",
            "io.github.inference4j.genai.vision.VisionLanguageModel",
            "io.github.inference4j.genai.audio.WhisperSpeechModel");

    @Override
    public String getDescription() {
        return "Configures GraalVM Native Image metadata for ONNX Runtime 1.32.0 and inference4j";
    }

    @Override
    public void duringSetup(DuringSetupAccess access) {
        AwtNativeSupport.registerDuringSetup(access);
    }

    @Override
    public void beforeAnalysis(BeforeAnalysisAccess access) {
        RuntimeClassInitialization.initializeAtRunTime(RUNTIME_INIT_TARGETS.toArray(String[]::new));
        AwtNativeSupport.registerBeforeAnalysis(access);

        Class<?> ortClass = access.findClassByName(ORT_CLASS);
        if (ortClass != null) {
            access.registerReachabilityHandler(a -> registerOrtMetadata(a, ortClass), ortClass);
        }

        Class<?> labelsClass = access.findClassByName(LABELS_CLASS);
        if (labelsClass != null) {
            access.registerReachabilityHandler(a -> registerVisionLabels(labelsClass), labelsClass);
        }

        Class<?> dashboardController = access.findClassByName(DASHBOARD_CONTROLLER_CLASS);
        Class<?> cacheService = access.findClassByName(MODEL_CACHE_SERVICE_CLASS);
        if (dashboardController != null && cacheService != null) {
            access.registerReachabilityHandler(a -> registerDashboardAssets(cacheService), dashboardController);
        }

        for (String genaiClassName : GENAI_TASK_CLASSES) {
            Class<?> genaiClass = access.findClassByName(genaiClassName);
            if (genaiClass != null) {
                access.registerReachabilityHandler(
                        a -> checkGenaiAllowed(System.getProperty(ALLOW_GENAI_PROPERTY)), genaiClass);
            }
        }
    }

    private static void registerOrtMetadata(DuringAnalysisAccess access, Class<?> ortClass) {
        ClassLoader loader = ortClass.getClassLoader();
        for (String typeName : ORT_JNI_TYPES) {
            Class<?> type = access.findClassByName(typeName);
            if (type == null) {
                type = loadArrayOrClass(typeName, loader);
            }
            if (type == null) {
                continue;
            }
            RuntimeJNIAccess.register(type);
            if (!type.isArray()) {
                RuntimeJNIAccess.register(type.getDeclaredConstructors());
                RuntimeJNIAccess.register(type.getDeclaredMethods());
                RuntimeJNIAccess.register(type.getDeclaredFields());
            }
        }

        String platform = resolveTargetPlatform(System.getProperty(PLATFORM_PROPERTY));
        Module ortModule = ortClass.getModule();
        for (String resourcePath : nativeLibraryPaths(platform)) {
            if (loader.getResource(resourcePath) != null) {
                RuntimeResourceAccess.addResource(ortModule, resourcePath);
            }
        }
    }

    private static void registerVisionLabels(Class<?> labelsClass) {
        Module coreModule = labelsClass.getModule();
        for (String resource : VISION_LABEL_RESOURCES) {
            RuntimeResourceAccess.addResource(coreModule, resource);
        }
    }

    private static void registerDashboardAssets(Class<?> cacheServiceClass) {
        Module coreModule = cacheServiceClass.getModule();
        for (String asset : DASHBOARD_ASSETS) {
            RuntimeResourceAccess.addResource(coreModule, DASHBOARD_STATIC_PREFIX + asset);
        }
    }

    private static String resolveTargetPlatform(String override) {
        if (override != null && !override.isBlank()) {
            return resolvePlatform(override, "", "");
        }
        if (Platform.includedIn(Platform.LINUX_AMD64.class)) {
            return "linux-x64";
        }
        if (Platform.includedIn(Platform.LINUX_AARCH64.class)) {
            return "linux-aarch64";
        }
        if (Platform.includedIn(Platform.MACOS_AARCH64.class) || Platform.includedIn(Platform.DARWIN_AARCH64.class)) {
            return "osx-aarch64";
        }
        if (Platform.includedIn(Platform.WINDOWS_AMD64.class)) {
            return "win-x64";
        }
        return resolvePlatform(null, System.getProperty("os.name", ""), System.getProperty("os.arch", ""));
    }

    static String resolvePlatform(String override, String osName, String osArch) {
        if (override != null && !override.isBlank()) {
            String trimmed = override.trim();
            if (!PLATFORM_PATTERN.matcher(trimmed).matches()) {
                throw new IllegalArgumentException(
                        "Invalid -D" + PLATFORM_PROPERTY + " value '" + trimmed
                                + "': expected lowercase alphanumeric, '-' or '_' "
                                + "(e.g. linux-x64, linux-aarch64, osx-aarch64, win-x64)");
            }
            return trimmed;
        }
        String os = detectOs(osName);
        String arch = detectArch(osArch);
        return os + "-" + arch;
    }

    static List<String> nativeLibraryPaths(String platform) {
        String prefix = "ai/onnxruntime/native/" + platform + "/";
        List<String> files = switch (platform) {
            case "linux-x64", "linux-aarch64" -> List.of(
                    "libonnxruntime.so",
                    "libonnxruntime4j_jni.so",
                    "libonnxruntime_providers_shared.so",
                    "libonnxruntime_providers_cuda.so");
            case "osx-aarch64" -> List.of(
                    "libonnxruntime.dylib",
                    "libonnxruntime4j_jni.dylib");
            case "win-x64" -> List.of(
                    "onnxruntime.dll",
                    "onnxruntime4j_jni.dll",
                    "onnxruntime_providers_shared.dll",
                    "onnxruntime_providers_cuda.dll");
            default -> List.of();
        };
        List<String> paths = new ArrayList<>(files.size());
        for (String file : files) {
            paths.add(prefix + file);
        }
        return paths;
    }

    static void checkGenaiAllowed(String allowProperty) {
        if (!"true".equalsIgnoreCase(allowProperty)) {
            throw new IllegalStateException(
                    "inference4j-genai (onnxruntime-genai) is JVM-only in v1 and cannot be compiled into a "
                            + "GraalVM Native Image by default. Remove inference4j-genai from the native build, "
                            + "or pass -D" + ALLOW_GENAI_PROPERTY + "=true to override this guard.");
        }
    }

    private static Class<?> loadArrayOrClass(String typeName, ClassLoader loader) {
        try {
            return Class.forName(typeName, false, loader);
        } catch (ClassNotFoundException ex) {
            return null;
        }
    }

    private static String detectOs(String osName) {
        String lower = osName.toLowerCase(Locale.ROOT);
        if (lower.contains("mac") || lower.contains("darwin")) {
            return "osx";
        }
        if (lower.contains("win")) {
            return "win";
        }
        return "linux";
    }

    private static String detectArch(String osArch) {
        String lower = osArch.toLowerCase(Locale.ROOT);
        if ("aarch64".equals(lower) || "arm64".equals(lower)) {
            return "aarch64";
        }
        if ("amd64".equals(lower) || "x86_64".equals(lower)) {
            return "x64";
        }
        return lower;
    }
}
