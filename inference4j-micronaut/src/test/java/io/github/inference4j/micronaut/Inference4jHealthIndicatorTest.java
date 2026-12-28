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

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import io.github.inference4j.model.CachedFile;
import io.github.inference4j.model.CachedModel;
import io.github.inference4j.model.CachedSnapshot;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.vision.ObjectDetector;
import io.micronaut.context.ApplicationContext;
import io.micronaut.health.HealthStatus;
import io.micronaut.management.health.indicator.HealthResult;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.reactivestreams.Subscriber;
import org.reactivestreams.Subscription;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class Inference4jHealthIndicatorTest {

    @BeforeAll
    static void seedModelCache() throws IOException {
        Path cache = Path.of(System.getProperty("inference4j.cache.dir"));
        Path det = Files.createDirectories(cache.resolve("inference4j/dfine-small-coco"));
        try (InputStream stub = Inference4jHealthIndicatorTest.class.getResourceAsStream("/detector-stub.onnx")) {
            Files.copy(stub, det.resolve("model.onnx"), StandardCopyOption.REPLACE_EXISTING);
        }
    }

    @Test
    void reportsUnknownWhenNoTasksConfigured() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            HealthResult result = await(ctx.getBean(Inference4jHealthIndicator.class));
            assertThat(result.getName()).isEqualTo("inference4j");
            assertThat(result.getStatus()).isEqualTo(HealthStatus.UNKNOWN);
            assertThat(details(result)).containsEntry("tasks", 0).containsEntry("loadedTasks", 0);
        }
    }

    @Test
    void reportsUpWithoutInstantiatingLazyTaskBeans() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of(
                "inference4j.vision.object-detector.enabled", true))) {
            Inference4jHealthIndicator indicator = ctx.getBean(Inference4jHealthIndicator.class);
            HealthResult before = await(indicator);
            assertThat(before.getStatus()).isEqualTo(HealthStatus.UP);
            assertThat(details(before)).containsEntry("tasks", 1).containsEntry("loadedTasks", 0);
            assertThat(ctx.getActiveBeanRegistrations(ObjectDetector.class)).isEmpty();

            ctx.getBean(ObjectDetector.class);
            HealthResult after = await(indicator);
            assertThat(details(after)).containsEntry("tasks", 1).containsEntry("loadedTasks", 1);
        }
    }

    @Test
    void includesStaleModelsAndUpdatesAvailable() {
        ModelCache cache = mock(ModelCache.class);
        CachedSnapshot oldActive = new CachedSnapshot("rev1", false, 1,
                List.of(new CachedFile("model.onnx", "id-old", 100L)), 100L);
        CachedSnapshot current = new CachedSnapshot("rev2", true, 0,
                List.of(new CachedFile("model.onnx", "id-new", 120L)), 120L);
        CachedModel stale = new CachedModel("inference4j/model-a", "rev2", Instant.EPOCH, "rev3",
                true, List.of(oldActive, current), 220L);
        when(cache.list()).thenReturn(List.of(stale));

        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of("inference4j.vision.object-detector.enabled", true))
                .singletons(cache)
                .start()) {
            HealthResult result = await(ctx.getBean(Inference4jHealthIndicator.class));
            assertThat(result.getStatus()).isEqualTo(HealthStatus.UP);
            Map<String, Object> map = details(result);
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> staleModels = (List<Map<String, Object>>) map.get("staleModels");
            assertThat(staleModels).hasSize(1);
            assertThat(staleModels.get(0))
                    .containsEntry("repo", "inference4j/model-a")
                    .containsEntry("cachedRevision", "rev2")
                    .containsEntry("loadedRevisions", List.of("rev1"));
            assertThat(map).containsEntry("updatesAvailable", List.of("inference4j/model-a"));
        }
    }

    @Test
    void disabledWhenPropertyIsFalse() {
        try (ApplicationContext ctx = ApplicationContext.run(Map.of("inference4j.health.enabled", false))) {
            assertThat(ctx.containsBean(Inference4jHealthIndicator.class)).isFalse();
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> details(HealthResult result) {
        return (Map<String, Object>) result.getDetails();
    }

    private static HealthResult await(Inference4jHealthIndicator indicator) {
        CompletableFuture<HealthResult> future = new CompletableFuture<>();
        indicator.getResult().subscribe(new Subscriber<>() {
            @Override
            public void onSubscribe(Subscription s) {
                s.request(1);
            }

            @Override
            public void onNext(HealthResult result) {
                future.complete(result);
            }

            @Override
            public void onError(Throwable t) {
                future.completeExceptionally(t);
            }

            @Override
            public void onComplete() {
                if (!future.isDone()) {
                    future.completeExceptionally(new IllegalStateException("No HealthResult emitted"));
                }
            }
        });
        return future.orTimeout(5, TimeUnit.SECONDS).join();
    }
}
