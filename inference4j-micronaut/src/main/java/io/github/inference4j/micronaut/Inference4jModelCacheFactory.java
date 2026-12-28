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

import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.model.ModelSource;
import io.micronaut.context.BeanProvider;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for the shared {@link ModelSource}, {@link ModelCache}, and {@link ModelCacheService}.
 */
@Factory
public class Inference4jModelCacheFactory {

    @Singleton
    @Requires(missingBeans = ModelSource.class)
    public HuggingFaceModelSource huggingFaceModelSource(Inference4jProperties properties) {
        HuggingFaceModelSource.Builder builder = HuggingFaceModelSource.builder();
        if (properties.getCacheDir() != null) {
            builder.cacheDir(properties.getCacheDir());
        }
        if (properties.getOffline() != null) {
            builder.offline(properties.getOffline());
        }
        return builder.build();
    }

    /**
     * Exposes the cache backing the context's {@link HuggingFaceModelSource} bean when present, otherwise
     * {@link ModelCache#defaultCache()}.
     */
    @Singleton
    @Requires(missingBeans = ModelCache.class)
    public ModelCache modelCache(BeanProvider<HuggingFaceModelSource> sourceProvider) {
        return sourceProvider.isUnique()
                ? sourceProvider.get().cache()
                : ModelCache.defaultCache();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(missingBeans = ModelCacheService.class)
    public ModelCacheService modelCacheService(ModelCache modelCache) {
        return new ModelCacheService(modelCache);
    }
}
