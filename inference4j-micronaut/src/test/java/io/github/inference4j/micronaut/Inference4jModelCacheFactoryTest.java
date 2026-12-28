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
import java.util.Map;

import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.model.ModelSource;
import io.micronaut.context.ApplicationContext;
import io.micronaut.context.annotation.Bean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class Inference4jModelCacheFactoryTest {

    @TempDir
    Path tempDir;

    @Test
    void wiresDefaultModelSourceCacheAndService() {
        ModelCacheService service;
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.cache-dir", tempDir.toString(),
                "inference4j.offline", true))) {
            ModelSource source = ctx.getBean(ModelSource.class);
            assertThat(source).isInstanceOf(HuggingFaceModelSource.class);
            ModelCache cache = ctx.getBean(ModelCache.class);
            assertThat(cache).isSameAs(((HuggingFaceModelSource) source).cache());
            assertThat(cache.directory()).isEqualTo(tempDir);
            service = ctx.getBean(ModelCacheService.class);
            assertThat(service).isNotNull();
            assertThat(ctx.getBeanDefinition(ModelCacheService.class).stringValue(Bean.class, "preDestroy"))
                    .contains("close");
        }
    }

    @Test
    void customModelSourceOverridesDefaultAndFallsBackToDefaultCache() {
        ModelSource custom = mock(ModelSource.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .singletons(custom)
                .start()) {
            assertThat(ctx.getBean(ModelSource.class)).isSameAs(custom);
            assertThat(ctx.containsBean(HuggingFaceModelSource.class)).isFalse();
            assertThat(ctx.getBean(ModelCache.class)).isNotNull();
        }
    }

    @Test
    void setsNativeLibraryPathOnlyWhenUnset() {
        String key = Inference4jNativeLibraryInitializer.ORT_NATIVE_PATH_PROPERTY;
        String previous = System.getProperty(key);
        try {
            System.clearProperty(key);
            try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                    "inference4j.native-library-path", tempDir.toString()))) {
                assertThat(System.getProperty(key)).isEqualTo(tempDir.toAbsolutePath().toString());
            }

            System.setProperty(key, "/preset/ort-native");
            try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                    "inference4j.native-library-path", tempDir.toString()))) {
                assertThat(System.getProperty(key)).isEqualTo("/preset/ort-native");
            }
        } finally {
            if (previous == null) {
                System.clearProperty(key);
            } else {
                System.setProperty(key, previous);
            }
        }
    }
}
