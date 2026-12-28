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

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Properties;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class Inference4jNativeFeatureTest {

    @Test
    void nativeImagePropertiesRegistersFeatureAndHttps() throws IOException {
        String resource = "META-INF/native-image/io.github.inference4j/inference4j-micronaut/native-image.properties";
        try (InputStream in = getClass().getClassLoader().getResourceAsStream(resource)) {
            assertThat(in).isNotNull();
            Properties props = new Properties();
            props.load(in);
            assertThat(props.getProperty("Args"))
                    .contains("--features=" + Inference4jNativeFeature.class.getName())
                    .contains("--enable-url-protocols=https");
        }
    }

    @Test
    void allOrtJniTypesResolveOnClasspath() {
        ClassLoader loader = getClass().getClassLoader();
        for (String typeName : Inference4jNativeFeature.ORT_JNI_TYPES) {
            assertThatCode(() -> Class.forName(typeName, false, loader))
                    .as("JNI type %s must exist on ORT 1.32.0 classpath", typeName)
                    .doesNotThrowAnyException();
        }
    }

    @Test
    void coreOrtNativeLibrariesExistForEverySupportedPlatform() {
        ClassLoader loader = getClass().getClassLoader();
        for (String platform : List.of("linux-x64", "linux-aarch64", "osx-aarch64", "win-x64")) {
            List<String> paths = Inference4jNativeFeature.nativeLibraryPaths(platform);
            List<String> required = paths.stream()
                    .filter(p -> !p.contains("_providers_cuda"))
                    .filter(p -> !(platform.startsWith("linux-") && p.contains("_providers_shared")))
                    .toList();
            assertThat(required).isNotEmpty();
            for (String path : required) {
                assertThat(loader.getResource(path))
                        .as("ORT native resource %s must exist", path)
                        .isNotNull();
            }
        }
    }

    @Test
    void allReachabilityTargetClassesResolveOnClasspath() {
        ClassLoader loader = getClass().getClassLoader();
        for (String className : List.of(
                Inference4jNativeFeature.ORT_CLASS,
                Inference4jNativeFeature.LABELS_CLASS,
                Inference4jNativeFeature.DASHBOARD_CONTROLLER_CLASS,
                Inference4jNativeFeature.MODEL_CACHE_SERVICE_CLASS)) {
            assertThatCode(() -> Class.forName(className, false, loader))
                    .as("reachability target %s must exist", className)
                    .doesNotThrowAnyException();
        }
        for (String className : Inference4jNativeFeature.GENAI_TASK_CLASSES) {
            assertThatCode(() -> Class.forName(className, false, loader))
                    .as("genai guard target %s must exist", className)
                    .doesNotThrowAnyException();
        }
    }

    @Test
    void visionLabelsAndDashboardAssetsExistOnClasspath() {
        ClassLoader loader = getClass().getClassLoader();
        for (String label : Inference4jNativeFeature.VISION_LABEL_RESOURCES) {
            assertThat(loader.getResource(label)).as("label resource %s", label).isNotNull();
        }
        for (String asset : Inference4jNativeFeature.DASHBOARD_ASSETS) {
            String fullPath = Inference4jNativeFeature.DASHBOARD_STATIC_PREFIX + asset;
            assertThat(loader.getResource(fullPath)).as("dashboard asset %s", fullPath).isNotNull();
        }
    }

    @Test
    void resolvesAndValidatesTargetPlatform() {
        assertThat(Inference4jNativeFeature.resolvePlatform("  linux-x64  ", "Mac OS X", "aarch64"))
                .isEqualTo("linux-x64");
        assertThat(Inference4jNativeFeature.resolvePlatform(null, "Mac OS X", "aarch64"))
                .isEqualTo("osx-aarch64");
        assertThat(Inference4jNativeFeature.resolvePlatform("", "Linux", "amd64"))
                .isEqualTo("linux-x64");
        assertThat(Inference4jNativeFeature.resolvePlatform(null, "Linux", "aarch64"))
                .isEqualTo("linux-aarch64");
        assertThat(Inference4jNativeFeature.resolvePlatform(null, "Windows 11", "x86_64"))
                .isEqualTo("win-x64");

        assertThatThrownBy(() -> Inference4jNativeFeature.resolvePlatform("../linux-x64", "Linux", "amd64"))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining(Inference4jNativeFeature.PLATFORM_PROPERTY);
    }

    @Test
    void runtimeInitOmitsMultimodalPackage() {
        assertThat(Inference4jNativeFeature.RUNTIME_INIT_TARGETS)
                .containsExactlyInAnyOrder(
                        "ai.onnxruntime",
                        "io.github.inference4j.vision",
                        "io.github.inference4j.preprocessing.image",
                        "io.github.inference4j.model.HuggingFaceModelSource");
    }

    @Test
    void blocksGenaiInNativeImageUnlessExplicitlyOverridden() {
        assertThatThrownBy(() -> Inference4jNativeFeature.checkGenaiAllowed(null))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining(Inference4jNativeFeature.ALLOW_GENAI_PROPERTY);
        assertThatThrownBy(() -> Inference4jNativeFeature.checkGenaiAllowed("false"))
                .isInstanceOf(IllegalStateException.class);
        assertThatCode(() -> Inference4jNativeFeature.checkGenaiAllowed("true")).doesNotThrowAnyException();
    }
}
