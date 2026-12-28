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

import com.fasterxml.jackson.annotation.JsonInclude;
import io.github.inference4j.dashboard.CacheError;
import io.github.inference4j.dashboard.CacheSummary;
import io.github.inference4j.dashboard.DiskUsage;
import io.github.inference4j.dashboard.ModelCheck;
import io.github.inference4j.dashboard.ModelView;
import io.github.inference4j.dashboard.UpdateStatus;
import io.github.inference4j.model.CachedFile;
import io.github.inference4j.model.CachedModel;
import io.github.inference4j.model.CachedSnapshot;
import io.github.inference4j.model.EvictionResult;
import io.github.inference4j.model.ModelRevision;
import io.micronaut.serde.annotation.SerdeImport;

/**
 * Compile-time Micronaut Serialization imports for the {@code inference4j-core} cache and dashboard records,
 * enabling reflection-free JSON serialization in both JVM and GraalVM Native Image builds.
 *
 * <p>Uses {@link JsonInclude.Include#NON_NULL} via mixin so empty lists ({@code []}, e.g. {@code removed},
 * {@code inUse}, {@code snapshots}, {@code changedFiles}) are always emitted rather than stripped by Micronaut
 * Serde's default {@code NON_EMPTY} inclusion.
 */
@SerdeImport(value = CacheSummary.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = DiskUsage.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = ModelView.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = ModelCheck.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = CacheError.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = UpdateStatus.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = CachedModel.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = CachedSnapshot.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = CachedFile.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = EvictionResult.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
@SerdeImport(value = ModelRevision.class, mixin = Inference4jSerdeImports.NonNullMixin.class)
public final class Inference4jSerdeImports {

    private Inference4jSerdeImports() {
    }

    @JsonInclude(JsonInclude.Include.NON_NULL)
    interface NonNullMixin {
    }
}
