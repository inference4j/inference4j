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

import io.micronaut.context.ApplicationContext;
import io.micronaut.http.HttpRequest;
import io.micronaut.http.HttpResponse;
import io.micronaut.http.HttpStatus;
import io.micronaut.http.client.BlockingHttpClient;
import io.micronaut.http.client.HttpClient;
import io.micronaut.http.client.exceptions.HttpClientResponseException;
import io.micronaut.runtime.server.EmbeddedServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class DashboardWebTest {

    @TempDir
    Path tempDir;

    @Test
    void disabledByDefault() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.containsBean(Inference4jDashboardController.class)).isFalse();
        }
    }

    @Test
    void servesStaticPageAndReadOnlyApi() throws Exception {
        try (TestModelCache cache = new TestModelCache(tempDir, "inference4j/silero-vad");
                ApplicationContext ctx = ApplicationContext.builder()
                        .properties(Map.of(
                                "micronaut.server.port", -1,
                                "micronaut.http.client.follow-redirects", false,
                                "inference4j.dashboard.enabled", true))
                        .singletons(cache.source())
                        .start();
                EmbeddedServer server = ctx.getBean(EmbeddedServer.class).start();
                HttpClient rawClient = ctx.createBean(HttpClient.class, server.getURL())) {
            BlockingHttpClient client = rawClient.toBlocking();

            HttpResponse<String> redirect = client.exchange(HttpRequest.GET("/inference4j"), String.class);
            assertThat(redirect.code()).isEqualTo(HttpStatus.TEMPORARY_REDIRECT.getCode());
            assertThat(redirect.header("Location")).isEqualTo("inference4j/");

            HttpResponse<String> html = client.exchange(HttpRequest.GET("/inference4j/"), String.class);
            assertThat(html.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(html.body()).contains("<html");
            assertThat(html.header("Cache-Control")).isEqualTo("no-cache");

            HttpResponse<String> info = client.exchange(HttpRequest.GET("/inference4j/api/info"), String.class);
            assertThat(info.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(info.body()).contains("\"readOnly\":true");

            HttpResponse<String> summary = client.exchange(HttpRequest.GET("/inference4j/api/cache"), String.class);
            assertThat(summary.code()).isEqualTo(HttpStatus.OK.getCode());

            HttpResponse<String> models = client.exchange(
                    HttpRequest.GET("/inference4j/api/cache/models"), String.class);
            assertThat(models.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(models.body()).contains("inference4j/silero-vad");

            HttpResponse<String> one = client.exchange(
                    HttpRequest.GET("/inference4j/api/cache/model?repo=inference4j/silero-vad"), String.class);
            assertThat(one.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(one.body()).contains("\"snapshots\":[");

            HttpResponse<String> js = client.exchange(HttpRequest.GET("/inference4j/dashboard.js"), String.class);
            assertThat(js.code()).isEqualTo(HttpStatus.OK.getCode());

            assertThatThrownBy(() -> client.exchange(
                    HttpRequest.GET("/inference4j/../../etc/passwd"), String.class))
                    .isInstanceOf(HttpClientResponseException.class)
                    .extracting(ex -> ((HttpClientResponseException) ex).code())
                    .isEqualTo(HttpStatus.NOT_FOUND.getCode());

            assertThatThrownBy(() -> client.exchange(
                    HttpRequest.POST("/inference4j/api/cache/prune", ""), String.class))
                    .isInstanceOf(HttpClientResponseException.class)
                    .extracting(ex -> ((HttpClientResponseException) ex).code())
                    .isEqualTo(HttpStatus.FORBIDDEN.getCode());
        }
    }

    @Test
    void writableModeSupportsCustomPathUpdateEvictAndPrune() throws Exception {
        try (TestModelCache cache = new TestModelCache(tempDir, "inference4j/silero-vad")) {
            cache.publishNewVersion("inference4j/silero-vad", "weights v2");
            try (ApplicationContext ctx = ApplicationContext.builder()
                    .properties(Map.of(
                            "micronaut.server.port", -1,
                            "micronaut.http.client.follow-redirects", false,
                            "inference4j.dashboard.enabled", true,
                            "inference4j.dashboard.path", "/admin/models",
                            "inference4j.dashboard.read-only", false))
                    .singletons(cache.source())
                    .start();
                    EmbeddedServer server = ctx.getBean(EmbeddedServer.class).start();
                    HttpClient rawClient = ctx.createBean(HttpClient.class, server.getURL())) {
                BlockingHttpClient client = rawClient.toBlocking();

                HttpResponse<String> redirect = client.exchange(HttpRequest.GET("/admin/models"), String.class);
                assertThat(redirect.code()).isEqualTo(HttpStatus.TEMPORARY_REDIRECT.getCode());
                assertThat(redirect.header("Location")).isEqualTo("models/");

                HttpResponse<String> html = client.exchange(HttpRequest.GET("/admin/models/"), String.class);
                assertThat(html.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(html.body()).contains("<html");

                HttpResponse<String> info = client.exchange(HttpRequest.GET("/admin/models/api/info"), String.class);
                assertThat(info.body()).contains("\"readOnly\":false");

                HttpResponse<String> updated = client.exchange(
                        HttpRequest.POST("/admin/models/api/cache/update?repo=inference4j/silero-vad", ""),
                        String.class);
                assertThat(updated.code()).isEqualTo(HttpStatus.ACCEPTED.getCode());

                // Wait briefly for background update to finish before pruning/evicting
                long deadline = System.currentTimeMillis() + 5_000;
                while (System.currentTimeMillis() < deadline) {
                    String body = client.retrieve(
                            HttpRequest.GET("/admin/models/api/cache/model?repo=inference4j/silero-vad"));
                    if (!body.contains("\"updating\":true")) {
                        break;
                    }
                    Thread.sleep(25);
                }

                HttpResponse<String> pruned = client.exchange(
                        HttpRequest.POST("/admin/models/api/cache/prune", ""), String.class);
                assertThat(pruned.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(pruned.body()).contains("\"removed\":").contains("\"inUse\":[]");

                HttpResponse<String> evicted = client.exchange(
                        HttpRequest.DELETE("/admin/models/api/cache/model?repo=inference4j/silero-vad"), String.class);
                assertThat(evicted.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(evicted.body()).contains("\"removed\":").contains("\"inUse\":[]");
            }
        }
    }
}
