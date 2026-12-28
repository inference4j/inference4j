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
import java.util.Map;
import java.util.Optional;
import java.util.function.Supplier;

import io.github.inference4j.dashboard.CacheError;
import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.dashboard.ModelView;
import io.github.inference4j.dashboard.UpdateStatus;
import io.micronaut.context.annotation.Requires;
import io.micronaut.core.annotation.Nullable;
import io.micronaut.http.HttpHeaders;
import io.micronaut.http.HttpRequest;
import io.micronaut.http.HttpResponse;
import io.micronaut.http.HttpStatus;
import io.micronaut.http.MediaType;
import io.micronaut.http.annotation.Controller;
import io.micronaut.http.annotation.Delete;
import io.micronaut.http.annotation.Get;
import io.micronaut.http.annotation.PathVariable;
import io.micronaut.http.annotation.Post;
import io.micronaut.http.annotation.QueryValue;
import io.micronaut.serde.annotation.Serdeable;

/**
 * Standalone Micronaut controller serving {@code inference4j-core}'s model cache dashboard and JSON API.
 * Enabled with {@code inference4j.dashboard.enabled=true}; read-only by default.
 */
@Controller("${inference4j.dashboard.path:/inference4j}")
@Requires(classes = Controller.class)
@Requires(property = "inference4j.dashboard.enabled", value = "true")
public class Inference4jDashboardController {

    static final String STATIC_PREFIX = "io/github/inference4j/dashboard/static/";

    private static final Map<String, String> STATIC_ASSETS = Map.of(
            "index.html", "text/html; charset=utf-8",
            "dashboard.css", "text/css; charset=utf-8",
            "dashboard.js", "application/javascript; charset=utf-8",
            "vendor/alpine-3.17.5.min.js", "application/javascript; charset=utf-8",
            "vendor/chartist-1.5.0.css", "text/css; charset=utf-8",
            "vendor/chartist-1.5.0.min.js", "application/javascript; charset=utf-8",
            "vendor/THIRD-PARTY-LICENSES.txt", "text/plain; charset=utf-8");

    private final ModelCacheService service;
    private final boolean readOnly;
    private final String redirectTarget;

    public Inference4jDashboardController(ModelCacheService service, Inference4jProperties properties) {
        this.service = service;
        this.readOnly = properties.getDashboard().isReadOnly();
        String base = normalize(properties.getDashboard().getPath());
        this.redirectTarget = base.substring(base.lastIndexOf('/') + 1) + "/";
    }

    @Get("/")
    public HttpResponse<?> index(HttpRequest<?> request) {
        if (!request.getPath().endsWith("/")) {
            return HttpResponse.status(HttpStatus.TEMPORARY_REDIRECT)
                    .header(HttpHeaders.LOCATION, redirectTarget);
        }
        return serveStatic("index.html");
    }

    @Get("/api/info")
    public HttpResponse<InfoResponse> info() {
        return apiOk(new InfoResponse(readOnly));
    }

    @Get("/api/cache")
    public HttpResponse<?> summary() {
        return read(service::summary);
    }

    @Get("/api/cache/models")
    public HttpResponse<?> models() {
        return read(service::models);
    }

    @Get("/api/cache/model")
    public HttpResponse<?> model(@QueryValue @Nullable String repo, @QueryValue @Nullable Boolean check) {
        return handle(() -> {
            String repoId = requireRepo(repo);
            Optional<?> found = Boolean.TRUE.equals(check) ? service.check(repoId) : service.model(repoId);
            return found.<HttpResponse<?>>map(Inference4jDashboardController::apiOk)
                    .orElseGet(() -> notCached(repoId));
        });
    }

    @Post("/api/cache/update")
    public HttpResponse<?> update(@QueryValue @Nullable String repo) {
        return write(() -> {
            String repoId = requireRepo(repo);
            Optional<UpdateStatus> status = service.startUpdate(repoId);
            if (status.isEmpty()) {
                return notCached(repoId);
            }
            String canonical = service.model(repoId).map(ModelView::repoId).orElse(repoId);
            return HttpResponse.status(HttpStatus.ACCEPTED)
                    .header(HttpHeaders.CACHE_CONTROL, "no-store")
                    .contentType(MediaType.APPLICATION_JSON_TYPE)
                    .body(new UpdateResponse(canonical, ModelsEndpoint.statusName(status.get())));
        });
    }

    @Delete("/api/cache/model")
    public HttpResponse<?> evict(@QueryValue @Nullable String repo, @QueryValue @Nullable String revision) {
        return write(() -> {
            String repoId = requireRepo(repo);
            if (revision == null) {
                return service.evict(repoId)
                        .<HttpResponse<?>>map(Inference4jDashboardController::apiOk)
                        .orElseGet(() -> notCached(repoId));
            }
            if (revision.isBlank()) {
                return error(HttpStatus.BAD_REQUEST, "The 'revision' parameter must not be blank");
            }
            if (service.model(repoId).isEmpty()) {
                return notCached(repoId);
            }
            return service.evict(repoId, revision)
                    .<HttpResponse<?>>map(Inference4jDashboardController::apiOk)
                    .orElseGet(() -> error(HttpStatus.NOT_FOUND,
                            repoId + " has no cached snapshot at revision " + revision));
        });
    }

    @Post("/api/cache/prune")
    public HttpResponse<?> prune() {
        return write(() -> apiOk(service.prune()));
    }

    @Get("/{+asset}")
    public HttpResponse<?> asset(@PathVariable String asset) {
        return serveStatic(asset);
    }

    private HttpResponse<?> serveStatic(String relativePath) {
        String contentType = STATIC_ASSETS.get(relativePath);
        if (contentType == null) {
            return error(HttpStatus.NOT_FOUND, "Not found");
        }
        byte[] bytes = loadAsset(STATIC_PREFIX + relativePath);
        if (bytes == null) {
            return error(HttpStatus.NOT_FOUND, "Not found");
        }
        return HttpResponse.ok(bytes)
                .header(HttpHeaders.CONTENT_TYPE, contentType)
                .header(HttpHeaders.CACHE_CONTROL, "no-cache");
    }

    private static byte[] loadAsset(String resourcePath) {
        ClassLoader tccl = Thread.currentThread().getContextClassLoader();
        if (tccl != null) {
            try (InputStream in = tccl.getResourceAsStream(resourcePath)) {
                if (in != null) {
                    return in.readAllBytes();
                }
            } catch (IOException ex) {
                return null;
            }
        }
        try (InputStream in = Inference4jDashboardController.class.getClassLoader().getResourceAsStream(resourcePath)) {
            return in != null ? in.readAllBytes() : null;
        } catch (IOException ex) {
            return null;
        }
    }

    private HttpResponse<?> read(Supplier<Object> supplier) {
        return handle(() -> apiOk(supplier.get()));
    }

    private HttpResponse<?> write(Supplier<HttpResponse<?>> action) {
        if (readOnly) {
            return error(HttpStatus.FORBIDDEN,
                    "The dashboard is read-only: set inference4j.dashboard.read-only=false to allow changes");
        }
        return handle(action);
    }

    private HttpResponse<?> handle(Supplier<HttpResponse<?>> action) {
        try {
            return action.get();
        } catch (MissingParameterException ex) {
            return error(HttpStatus.BAD_REQUEST, ex.getMessage());
        } catch (RuntimeException ex) {
            CacheError err = service.error(ex);
            return error(HttpStatus.valueOf(err.status()), err.message());
        }
    }

    static String normalize(String path) {
        String trimmed = path == null ? "" : path.trim();
        while (trimmed.endsWith("/")) {
            trimmed = trimmed.substring(0, trimmed.length() - 1);
        }
        if (trimmed.isEmpty()) {
            throw new IllegalArgumentException("inference4j.dashboard.path must not be empty or '/'");
        }
        return trimmed.startsWith("/") ? trimmed : "/" + trimmed;
    }

    private static String requireRepo(@Nullable String repo) {
        if (repo == null || repo.isBlank()) {
            throw new MissingParameterException("The 'repo' parameter is required");
        }
        return repo;
    }

    private static <T> HttpResponse<T> apiOk(T body) {
        return HttpResponse.ok(body)
                .header(HttpHeaders.CACHE_CONTROL, "no-store")
                .contentType(MediaType.APPLICATION_JSON_TYPE);
    }

    private static HttpResponse<ErrorResponse> notCached(String repo) {
        return error(HttpStatus.NOT_FOUND, repo + " is not cached");
    }

    private static HttpResponse<ErrorResponse> error(HttpStatus status, String message) {
        return HttpResponse.status(status)
                .header(HttpHeaders.CACHE_CONTROL, "no-store")
                .contentType(MediaType.APPLICATION_JSON_TYPE)
                .body(new ErrorResponse(status.getCode(), message));
    }

    private static final class MissingParameterException extends RuntimeException {
        MissingParameterException(String message) {
            super(message);
        }
    }

    @Serdeable
    public record InfoResponse(boolean readOnly) {
    }

    @Serdeable
    public record UpdateResponse(String repoId, String status) {
    }

    @Serdeable
    public record ErrorResponse(int status, String message) {
    }
}
