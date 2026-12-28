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

import java.time.Duration;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

import io.github.inference4j.InferenceTask;
import io.github.inference4j.generation.GenerativeTask;
import io.github.inference4j.model.CachedModel;
import io.github.inference4j.model.CachedSnapshot;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.micronaut.context.BeanContext;
import io.micronaut.context.BeanRegistration;
import io.micronaut.context.annotation.Requires;
import io.micronaut.core.async.publisher.Publishers;
import io.micronaut.health.HealthStatus;
import io.micronaut.inject.BeanDefinition;
import io.micronaut.management.health.indicator.HealthIndicator;
import io.micronaut.management.health.indicator.HealthResult;
import jakarta.inject.Singleton;
import org.reactivestreams.Publisher;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Micronaut {@link HealthIndicator} reporting configured and loaded inference4j task counts without instantiating
 * lazy task beans, plus TTL-cached local {@link ModelCache} staleness and update availability details.
 */
@Singleton
@Requires(classes = HealthIndicator.class)
@Requires(property = "inference4j.health.enabled", notEquals = "false")
public class Inference4jHealthIndicator implements HealthIndicator {

    private static final Logger logger = LoggerFactory.getLogger(Inference4jHealthIndicator.class);

    private final BeanContext beanContext;
    private final CachedListing listing;

    public Inference4jHealthIndicator(BeanContext beanContext, Inference4jProperties properties) {
        this.beanContext = beanContext;
        Duration ttl = Objects.requireNonNullElse(properties.getHealth().getModelCacheTtl(), Duration.ofSeconds(10));
        this.listing = new CachedListing(ttl);
    }

    @Override
    public Publisher<HealthResult> getResult() {
        int configuredTasks = countConfiguredTasks();
        int loadedTasks = countLoadedTasks();

        Map<String, Object> details = new LinkedHashMap<>();
        HealthStatus status;
        if (configuredTasks == 0) {
            status = HealthStatus.UNKNOWN;
            details.put("reason", "No inference4j tasks configured");
            details.put("tasks", 0);
            details.put("loadedTasks", 0);
        } else {
            status = HealthStatus.UP;
            details.put("tasks", configuredTasks);
            details.put("loadedTasks", loadedTasks);
        }

        beanContext.findBean(ModelCache.class).ifPresent(cache -> addCacheDetails(details, listing.get(cache)));

        return Publishers.just(HealthResult.builder("inference4j", status)
                .details(details)
                .build());
    }

    private int countConfiguredTasks() {
        // Deduplicate by BeanDefinition identity so WhisperSpeechModel (SpeechRecognizer + GenerativeTask) counts once
        Set<BeanDefinition<?>> definitions = Collections.newSetFromMap(new IdentityHashMap<>());
        definitions.addAll(beanContext.getBeanDefinitions(InferenceTask.class));
        definitions.addAll(beanContext.getBeanDefinitions(GenerativeTask.class));
        definitions.addAll(beanContext.getBeanDefinitions(PromptInjectionDetector.class));
        definitions.addAll(beanContext.getBeanDefinitions(ZeroShotEntityRecognizer.class));
        return definitions.size();
    }

    private int countLoadedTasks() {
        Set<Object> active = Collections.newSetFromMap(new IdentityHashMap<>());
        addActive(active, InferenceTask.class);
        addActive(active, GenerativeTask.class);
        addActive(active, PromptInjectionDetector.class);
        addActive(active, ZeroShotEntityRecognizer.class);
        return active.size();
    }

    private <T> void addActive(Set<Object> active, Class<T> type) {
        for (BeanRegistration<T> registration : beanContext.getActiveBeanRegistrations(type)) {
            active.add(registration.getBean());
        }
    }

    private static void addCacheDetails(Map<String, Object> details, List<CachedModel> models) {
        if (models == null) {
            return;
        }
        List<Map<String, Object>> stale = models.stream().filter(CachedModel::stale).map(model -> {
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("repo", model.repoId());
            entry.put("loadedRevisions", model.snapshots().stream()
                    .filter(snapshot -> !snapshot.current() && snapshot.leases() > 0)
                    .map(CachedSnapshot::revision)
                    .toList());
            entry.put("cachedRevision", model.revision());
            return entry;
        }).toList();
        List<String> updatesAvailable = models.stream()
                .filter(CachedModel::updateAvailable)
                .map(CachedModel::repoId)
                .toList();
        details.put("staleModels", stale);
        details.put("updatesAvailable", updatesAvailable);
    }

    private static final class CachedListing {

        private record Listing(ModelCache cache, long takenAt, List<CachedModel> models) {
        }

        private final AtomicReference<Listing> last = new AtomicReference<>();
        private final long ttlNanos;

        CachedListing(Duration ttl) {
            this.ttlNanos = ttl.toNanos();
        }

        List<CachedModel> get(ModelCache cache) {
            long now = System.nanoTime();
            Listing listing = last.get();
            if (listing != null && listing.cache() == cache && now - listing.takenAt() < ttlNanos) {
                return listing.models();
            }
            try {
                List<CachedModel> models = cache.list();
                last.set(new Listing(cache, now, models));
                return models;
            } catch (RuntimeException ex) {
                logger.debug("Cannot list the model cache: {}", ex.toString());
                return null;
            }
        }
    }
}
