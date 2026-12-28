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

import io.github.inference4j.micronaut.Inference4jProperties.ObjectDetectorProperties;
import io.github.inference4j.micronaut.Inference4jProperties.PoseDetectorProperties;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.vision.CraftTextDetector;
import io.github.inference4j.vision.DetrDetector;
import io.github.inference4j.vision.ImageClassifier;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PoseDetector;
import io.github.inference4j.vision.ResNetClassifier;
import io.github.inference4j.vision.RtmoPoseDetector;
import io.github.inference4j.vision.TextDetector;
import io.github.inference4j.vision.Yolo26Detector;
import io.github.inference4j.vision.YoloV8Detector;
import io.micronaut.context.annotation.Bean;
import io.micronaut.context.annotation.Factory;
import io.micronaut.context.annotation.Requires;
import jakarta.inject.Singleton;

/**
 * Micronaut factory for inference4j vision tasks.
 */
@Factory
@Requires(classes = ResNetClassifier.class)
public class Inference4jVisionFactory {

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.vision.image-classifier.enabled", value = "true")
    @Requires(missingBeans = ImageClassifier.class)
    public ImageClassifier imageClassifier(Inference4jProperties properties, ModelSource modelSource) {
        return ResNetClassifier.builder()
                .modelSource(modelSource)
                .modelId(properties.getVision().getImageClassifier().getModelId())
                .build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.vision.object-detector.enabled", value = "true")
    @Requires(missingBeans = ObjectDetector.class)
    public ObjectDetector objectDetector(Inference4jProperties properties, ModelSource modelSource) {
        ObjectDetectorProperties detector = properties.getVision().getObjectDetector();
        String modelId = detector.getModelId();
        return switch (detector.getArchitecture()) {
            case DETR -> DetrDetector.builder()
                    .modelSource(modelSource)
                    .modelId(modelId)
                    .build();
            case YOLOV8 -> YoloV8Detector.builder()
                    .modelSource(modelSource)
                    .modelId(modelId)
                    .build();
            case YOLO26 -> Yolo26Detector.builder()
                    .modelSource(modelSource)
                    .modelId(modelId)
                    .build();
        };
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.vision.pose-detector.enabled", value = "true")
    @Requires(missingBeans = PoseDetector.class)
    public PoseDetector poseDetector(Inference4jProperties properties, ModelSource modelSource) {
        PoseDetectorProperties pose = properties.getVision().getPoseDetector();
        RtmoPoseDetector.Builder builder = RtmoPoseDetector.builder()
                .modelSource(modelSource)
                .modelId(pose.getModelId());
        if (pose.getConfidenceThreshold() != null) {
            builder.confidenceThreshold(pose.getConfidenceThreshold());
        }
        return builder.build();
    }

    @Singleton
    @Bean(preDestroy = "close")
    @Requires(property = "inference4j.vision.text-detector.enabled", value = "true")
    @Requires(missingBeans = TextDetector.class)
    public TextDetector textDetector(Inference4jProperties properties, ModelSource modelSource) {
        return CraftTextDetector.builder()
                .modelSource(modelSource)
                .modelId(properties.getVision().getTextDetector().getModelId())
                .build();
    }
}
