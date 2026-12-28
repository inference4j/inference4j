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

import java.util.Map;

import io.github.inference4j.metrics.MicrometerRouterMetrics;
import io.github.inference4j.metrics.NoOpRouterMetrics;
import io.github.inference4j.metrics.RouterMetrics;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import io.micronaut.context.ApplicationContext;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class Inference4jMetricsFactoryTest {

    @Test
    void fallsBackToNoOpWhenNoMeterRegistryPresent() {
        try (ApplicationContext ctx = ApplicationContext.run()) {
            assertThat(ctx.getBean(RouterMetrics.class)).isSameAs(NoOpRouterMetrics.getInstance());
        }
    }

    @Test
    void usesMicrometerWhenMeterRegistryPresent() {
        MeterRegistry registry = new SimpleMeterRegistry();
        try (ApplicationContext ctx = ApplicationContext.builder()
                .singletons(registry)
                .start()) {
            assertThat(ctx.getBean(RouterMetrics.class)).isInstanceOf(MicrometerRouterMetrics.class);
        }
    }

    @Test
    void fallsBackToNoOpWhenMetricsDisabled() {
        MeterRegistry registry = new SimpleMeterRegistry();
        try (ApplicationContext ctx = ApplicationContext.builder()
                .properties(Map.of("inference4j.metrics.enabled", false))
                .singletons(registry)
                .start()) {
            assertThat(ctx.getBean(RouterMetrics.class)).isSameAs(NoOpRouterMetrics.getInstance());
        }
    }

    @Test
    void userBeanOverridesAutoConfiguredMetrics() {
        MeterRegistry registry = new SimpleMeterRegistry();
        RouterMetrics custom = mock(RouterMetrics.class);
        try (ApplicationContext ctx = ApplicationContext.builder()
                .singletons(registry, custom)
                .start()) {
            assertThat(ctx.getBean(RouterMetrics.class)).isSameAs(custom);
        }
    }
}
