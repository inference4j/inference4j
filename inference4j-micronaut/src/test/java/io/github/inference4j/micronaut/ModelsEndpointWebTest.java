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

class ModelsEndpointWebTest {

    @TempDir
    Path tempDir;

    @Test
    void readOnlyByDefaultListsAndInspectsRepos() throws Exception {
        try (TestModelCache cache = new TestModelCache(tempDir, "inference4j/silero-vad");
                ApplicationContext ctx = ApplicationContext.builder()
                        .properties(Map.of("micronaut.server.port", -1))
                        .singletons(cache.source())
                        .start();
                EmbeddedServer server = ctx.getBean(EmbeddedServer.class).start();
                HttpClient rawClient = HttpClient.create(server.getURL())) {
            BlockingHttpClient client = rawClient.toBlocking();

            HttpResponse<String> list = client.exchange(HttpRequest.GET("/models"), String.class);
            assertThat(list.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(list.body()).contains("inference4j/silero-vad");

            HttpResponse<String> one = client.exchange(
                    HttpRequest.GET("/models?repo=inference4j/silero-vad"), String.class);
            assertThat(one.code()).isEqualTo(HttpStatus.OK.getCode());
            assertThat(one.body()).contains("\"repoId\":\"inference4j/silero-vad\"");
            assertThat(one.body()).contains("\"snapshots\":[");

            assertThatThrownBy(() -> client.exchange(HttpRequest.GET("/models?repo=org/missing"), String.class))
                    .isInstanceOf(HttpClientResponseException.class)
                    .extracting(ex -> ((HttpClientResponseException) ex).code())
                    .isEqualTo(HttpStatus.NOT_FOUND.getCode());

            assertThatThrownBy(() -> client.exchange(
                    HttpRequest.POST("/models", Map.of("repo", "inference4j/silero-vad", "action", "update")),
                    String.class))
                    .isInstanceOf(HttpClientResponseException.class)
                    .extracting(ex -> ((HttpClientResponseException) ex).code())
                    .isEqualTo(HttpStatus.FORBIDDEN.getCode());

            assertThatThrownBy(() -> client.exchange(
                    HttpRequest.DELETE("/models?repo=inference4j/silero-vad"), String.class))
                    .isInstanceOf(HttpClientResponseException.class)
                    .extracting(ex -> ((HttpClientResponseException) ex).code())
                    .isEqualTo(HttpStatus.FORBIDDEN.getCode());
        }
    }

    @Test
    void unrestrictedAllowsCheckUpdateEvictAndPrune() throws Exception {
        try (TestModelCache cache = new TestModelCache(tempDir, "inference4j/silero-vad")) {
            cache.publishNewVersion("inference4j/silero-vad", "weights v2");
            try (ApplicationContext ctx = ApplicationContext.builder()
                    .properties(Map.of(
                            "micronaut.server.port", -1,
                            "inference4j.endpoints.models.read-only", false))
                    .singletons(cache.source())
                    .start();
                    EmbeddedServer server = ctx.getBean(EmbeddedServer.class).start();
                    HttpClient rawClient = HttpClient.create(server.getURL())) {
                BlockingHttpClient client = rawClient.toBlocking();

                HttpResponse<String> checked = client.exchange(
                        HttpRequest.GET("/models?repo=inference4j/silero-vad&check=true"), String.class);
                assertThat(checked.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(checked.body()).contains("\"updateAvailable\":true");

                assertThatThrownBy(() -> client.exchange(
                        HttpRequest.POST("/models", Map.of("repo", "inference4j/silero-vad", "action", "boom")),
                        String.class))
                        .isInstanceOf(HttpClientResponseException.class)
                        .extracting(ex -> ((HttpClientResponseException) ex).code())
                        .isEqualTo(HttpStatus.BAD_REQUEST.getCode());

                HttpResponse<String> updated = client.exchange(
                        HttpRequest.POST("/models", Map.of("repo", "inference4j/silero-vad", "action", "update")),
                        String.class);
                assertThat(updated.code()).isEqualTo(HttpStatus.ACCEPTED.getCode());
                assertThat(updated.body()).contains("\"action\":\"update\"");

                // Wait briefly for the background update to finish so eviction does not race an in-flight download
                long deadline = System.currentTimeMillis() + 5_000;
                while (System.currentTimeMillis() < deadline) {
                    String body = client.retrieve(HttpRequest.GET("/models?repo=inference4j/silero-vad"));
                    if (!body.contains("\"updating\":true")) {
                        break;
                    }
                    Thread.sleep(25);
                }

                HttpResponse<String> pruned = client.exchange(HttpRequest.DELETE("/models"), String.class);
                assertThat(pruned.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(pruned.body()).contains("\"removed\":").contains("\"inUse\":[]");

                HttpResponse<String> evicted = client.exchange(
                        HttpRequest.DELETE("/models?repo=inference4j/silero-vad"), String.class);
                assertThat(evicted.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(evicted.body())
                        .contains("inference4j/silero-vad")
                        .contains("\"inUse\":[]");

                HttpResponse<String> emptyList = client.exchange(HttpRequest.GET("/models"), String.class);
                assertThat(emptyList.code()).isEqualTo(HttpStatus.OK.getCode());
                assertThat(emptyList.body()).isEqualTo("{\"models\":[]}");
            }
        }
    }
}
