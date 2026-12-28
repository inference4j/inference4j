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

import java.time.Instant;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;

import com.fasterxml.jackson.annotation.JsonInclude;
import io.github.inference4j.dashboard.CacheError;
import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.dashboard.ModelCheck;
import io.github.inference4j.dashboard.ModelView;
import io.github.inference4j.dashboard.UpdateStatus;
import io.github.inference4j.model.CachedSnapshot;
import io.github.inference4j.model.EvictionResult;
import io.github.inference4j.model.ModelRevision;
import io.micronaut.context.annotation.Requires;
import io.micronaut.core.annotation.Nullable;
import io.micronaut.http.HttpResponse;
import io.micronaut.http.HttpStatus;
import io.micronaut.http.annotation.QueryValue;
import io.micronaut.management.endpoint.annotation.Delete;
import io.micronaut.management.endpoint.annotation.Endpoint;
import io.micronaut.management.endpoint.annotation.Read;
import io.micronaut.management.endpoint.annotation.Write;
import io.micronaut.serde.annotation.Serdeable;

/**
 * Micronaut Management {@code models} endpoint over {@link ModelCacheService}:
 *
 * <ul>
 *   <li>{@code GET /models}: lists every cached repo from local state.</li>
 *   <li>{@code GET /models?repo=<org>/<name>[&check=true]}: inspects one repo (optionally checking the Hub).</li>
 *   <li>{@code POST /models} with {@code {"repo":"...","action":"update"}}: starts a background update (202).</li>
 *   <li>{@code DELETE /models?repo=<org>/<name>[&revision=<rev>]}: evicts a repo or one snapshot.</li>
 *   <li>{@code DELETE /models}: prunes superseded snapshots across every repo.</li>
 * </ul>
 *
 * <p>Read-only by default: write and delete operations answer 403 unless
 * {@code inference4j.endpoints.models.read-only=false}.
 */
@Endpoint(id = "models", defaultEnabled = true, defaultSensitive = false)
@Requires(classes = Endpoint.class)
@Requires(property = "inference4j.endpoints.models.enabled", notEquals = "false")
public class ModelsEndpoint {

    private static final String UPDATE = "update";

    private final ModelCacheService service;
    private final boolean readOnly;

    public ModelsEndpoint(ModelCacheService service, Inference4jProperties properties) {
        this.service = Objects.requireNonNull(service, "service");
        this.readOnly = properties.getEndpoints().getModels().isReadOnly();
    }

    @Read
    public HttpResponse<?> read(@QueryValue @Nullable String repo, @QueryValue @Nullable Boolean check) {
        if (repo == null || repo.isBlank()) {
            return HttpResponse.ok(new ModelsDescriptor(
                    service.models().stream().map(ModelDescriptor::of).toList()));
        }
        try {
            Optional<ModelView> found = Boolean.TRUE.equals(check) ? service.check(repo) : service.model(repo);
            return found.<HttpResponse<?>>map(m -> HttpResponse.ok(ModelDescriptor.of(m)))
                    .orElseGet(() -> notCached(repo));
        } catch (RuntimeException ex) {
            return failure(ex);
        }
    }

    @Write
    public HttpResponse<?> write(@Nullable String repo, @Nullable String action) {
        if (readOnly) {
            return error(HttpStatus.FORBIDDEN,
                    "The models endpoint is read-only: set inference4j.endpoints.models.read-only=false to allow changes");
        }
        if (repo == null || repo.isBlank()) {
            return error(HttpStatus.BAD_REQUEST, "The 'repo' parameter is required");
        }
        if (!UPDATE.equals(action)) {
            return error(HttpStatus.BAD_REQUEST,
                    "Unknown action '" + action + "': expected '" + UPDATE + "'");
        }
        try {
            Optional<UpdateStatus> status = service.startUpdate(repo);
            if (status.isEmpty()) {
                return notCached(repo);
            }
            String id = service.model(repo).map(ModelView::repoId).orElse(repo);
            return HttpResponse.status(HttpStatus.ACCEPTED)
                    .body(new ActionDescriptor(id, UPDATE, statusName(status.get())));
        } catch (RuntimeException ex) {
            return failure(ex);
        }
    }

    @Delete
    public HttpResponse<?> delete(@QueryValue @Nullable String repo, @QueryValue @Nullable String revision) {
        if (readOnly) {
            return error(HttpStatus.FORBIDDEN,
                    "The models endpoint is read-only: set inference4j.endpoints.models.read-only=false to allow changes");
        }
        try {
            if (repo == null || repo.isBlank()) {
                return HttpResponse.ok(EvictionDescriptor.of(service.prune()));
            }
            if (revision == null) {
                return service.evict(repo)
                        .<HttpResponse<?>>map(r -> HttpResponse.ok(EvictionDescriptor.of(r)))
                        .orElseGet(() -> notCached(repo));
            }
            if (revision.isBlank()) {
                return error(HttpStatus.BAD_REQUEST, "The 'revision' parameter must not be blank");
            }
            if (service.model(repo).isEmpty()) {
                return notCached(repo);
            }
            return service.evict(repo, revision)
                    .<HttpResponse<?>>map(r -> HttpResponse.ok(EvictionDescriptor.of(r)))
                    .orElseGet(() -> error(HttpStatus.NOT_FOUND,
                            repo + " has no cached snapshot at revision " + revision));
        } catch (RuntimeException ex) {
            return failure(ex);
        }
    }

    static String statusName(UpdateStatus status) {
        return status.name().toLowerCase(Locale.ROOT).replace('_', '-');
    }

    private static HttpResponse<ErrorDescriptor> notCached(String repoId) {
        return error(HttpStatus.NOT_FOUND, repoId + " is not cached");
    }

    private HttpResponse<ErrorDescriptor> failure(RuntimeException ex) {
        CacheError error = service.error(ex);
        return error(HttpStatus.valueOf(error.status()), error.message());
    }

    private static HttpResponse<ErrorDescriptor> error(HttpStatus status, String message) {
        return HttpResponse.status(status).body(new ErrorDescriptor(status.getCode(), message));
    }

    @Serdeable
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record ModelsDescriptor(List<ModelDescriptor> models) {
    }

    @Serdeable
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record ModelDescriptor(String repoId, @Nullable String revision, @Nullable Instant lastChecked,
            @Nullable String remoteRevision, boolean updateAvailable, boolean stale, boolean updating,
            List<CachedSnapshot> snapshots, long sizeBytes, @Nullable ModelCheck check) {

        static ModelDescriptor of(ModelView model) {
            return new ModelDescriptor(model.repoId(), model.revision(), model.lastChecked(), model.remoteRevision(),
                    model.updateAvailable(), model.stale(), model.updating(), model.snapshots(), model.sizeBytes(),
                    model.check());
        }
    }

    @Serdeable
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record EvictionDescriptor(List<ModelRevision> removed, List<ModelRevision> inUse, long freedBytes) {

        static EvictionDescriptor of(EvictionResult result) {
            return new EvictionDescriptor(result.removed(), result.inUse(), result.freedBytes());
        }
    }

    @Serdeable
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record ActionDescriptor(String repoId, String action, String status) {
    }

    @Serdeable
    @JsonInclude(JsonInclude.Include.NON_NULL)
    public record ErrorDescriptor(int status, String message) {
    }
}
