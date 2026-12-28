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

package io.github.inference4j.vision;

import com.fasterxml.jackson.databind.JsonNode;
import io.github.inference4j.InferenceSession;
import io.github.inference4j.Tensor;
import io.github.inference4j.exception.ModelLoadException;
import io.github.inference4j.generation.EncoderDecoderSession;
import io.github.inference4j.generation.ForwardResult;
import io.github.inference4j.model.AbstractModelBuilder;
import io.github.inference4j.model.ModelFiles;
import io.github.inference4j.tokenizer.DecodingBpeTokenizer;
import io.github.inference4j.tokenizer.TokenDecoder;
import io.github.inference4j.tokenizer.TokenizerProvider;
import io.github.inference4j.tokenizer.UnigramTokenizer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Text line recognizer backed by Microsoft's TrOCR, a transformer that reads handwriting.
 *
 * <p>Reads one line of text per image, typically a crop of a {@link TextRegion} made with {@link QuadCrop}. An
 * image encoder looks at the whole line, resized to 384 × 384 pixels, and a text decoder then writes it token by
 * token, each step choosing the most likely token given the image and the text so far. That makes TrOCR slower than
 * {@link PaddleTextRecognizer}, which reads a line in a single pass, but it reads handwriting, which the PaddleOCR
 * models do not. TrOCR reads English only.
 *
 * <h2>Presets</h2>
 * <pre>{@code
 * try (var recognizer = TrOcrRecognizer.smallHandwritten().build()) {   // handwriting, 405 MB (default)
 *     RecognizedText line = recognizer.recognize(lineImage);
 * }
 * try (var recognizer = TrOcrRecognizer.baseHandwritten().build()) { ... }   // handwriting, 2.7 GB, more accurate
 * try (var recognizer = TrOcrRecognizer.smallPrinted().build()) { ... }      // printed receipts, 405 MB
 * try (var recognizer = TrOcrRecognizer.basePrinted().build()) { ... }       // printed receipts, 2.7 GB
 * }</pre>
 *
 * <p>The handwritten checkpoints were fine-tuned on the IAM Handwriting Database and the printed ones on SROIE
 * receipts; both datasets are published for research. The weights are MIT-licensed.
 *
 * <p>To read a page, let {@link OcrPipeline} find the lines:
 * <pre>{@code
 * try (var ocr = OcrPipeline.builder()
 *         .recognizer(TrOcrRecognizer.smallHandwritten().build())
 *         .build()) {
 *     List<TextLine> lines = ocr.read(Path.of("letter.jpg"));
 * }
 * }</pre>
 *
 * <p>The model directory is a HuggingFace Optimum {@code image-to-text-with-past} export:
 * {@code encoder_model.onnx}, {@code decoder_model.onnx} and {@code decoder_with_past_model.onnx}, with
 * {@code config.json}, {@code generation_config.json} (the start and end tokens),
 * {@code preprocessor_config.json} and the tokenizer's files.
 *
 * <p>Thread-safe: the decoder keeps one key/value cache, so calls from several threads run one at a time. For
 * parallel recognition, build one recognizer per thread.
 *
 * @see OcrPipeline
 * @see PaddleTextRecognizer
 */
public class TrOcrRecognizer implements TextRecognizer {

    private static final Logger logger = LoggerFactory.getLogger(TrOcrRecognizer.class);

    private static final String SMALL_HANDWRITTEN_MODEL_ID = "inference4j/trocr-small-handwritten";
    private static final String BASE_HANDWRITTEN_MODEL_ID = "inference4j/trocr-base-handwritten";
    private static final String SMALL_PRINTED_MODEL_ID = "inference4j/trocr-small-printed";
    private static final String BASE_PRINTED_MODEL_ID = "inference4j/trocr-base-printed";

    /** Both TrOCR vocabularies (RoBERTa's and XLM-RoBERTa's) name their special tokens alike. */
    private static final List<String> SPECIAL_TOKENS = List.of("<s>", "<pad>", "</s>", "<unk>", "<mask>");

    private static final int DEFAULT_MAX_NEW_TOKENS = 64;
    private static final double RESCALE = 1.0 / 255.0;
    private static final int PIL_BILINEAR = 2;
    private static final int PIL_BICUBIC = 3;

    private final EncoderDecoderSession session;
    private final String imageInput;
    private final ImageProcessor processor;
    private final TokenDecoder decoder;
    private final int eosTokenId;
    private final int maxNewTokens;
    private final ReentrantLock lock = new ReentrantLock();
    private volatile boolean closed;

    private TrOcrRecognizer(EncoderDecoderSession session, String imageInput, ImageProcessor processor,
                            TokenDecoder decoder, int eosTokenId, int maxNewTokens) {
        this.session = session;
        this.imageInput = imageInput;
        this.processor = processor;
        this.decoder = decoder;
        this.eosTokenId = eosTokenId;
        this.maxNewTokens = maxNewTokens;
    }

    /**
     * TrOCR small, fine-tuned on handwriting (62M parameters, 405 MB), the default. About four times faster
     * than {@link #baseHandwritten()}.
     */
    public static Builder smallHandwritten() {
        return new Builder().modelId(SMALL_HANDWRITTEN_MODEL_ID);
    }

    /** TrOCR base, fine-tuned on handwriting (334M parameters, 2.7 GB): the more accurate handwriting model. */
    public static Builder baseHandwritten() {
        return new Builder().modelId(BASE_HANDWRITTEN_MODEL_ID).tokenizerProvider(DecodingBpeTokenizer.provider());
    }

    /** TrOCR small, fine-tuned on printed receipts (62M parameters, 405 MB). */
    public static Builder smallPrinted() {
        return new Builder().modelId(SMALL_PRINTED_MODEL_ID);
    }

    /** TrOCR base, fine-tuned on printed receipts (334M parameters, 2.7 GB). */
    public static Builder basePrinted() {
        return new Builder().modelId(BASE_PRINTED_MODEL_ID).tokenizerProvider(DecodingBpeTokenizer.provider());
    }

    /**
     * A builder for the default model, {@link #smallHandwritten()}. For another TrOCR export, set
     * {@link Builder#modelId(String)} and, for a base or large checkpoint, its
     * {@link Builder#tokenizerProvider(TokenizerProvider) tokenizer}.
     */
    public static Builder builder() {
        return smallHandwritten();
    }

    /**
     * Reads the text in an image of one line.
     *
     * @return the text and its confidence: the mean probability of the tokens read, 0 when nothing was read
     */
    @Override
    public RecognizedText recognize(BufferedImage lineImage) {
        if (closed) {
            throw new IllegalStateException("TrOcrRecognizer is closed");
        }
        Map<String, Tensor> image = Map.of(imageInput, processor.pixelValues(lineImage));
        int[] tokens = new int[maxNewTokens];
        int count = 0;
        double probabilitySum = 0;

        lock.lock();
        try {
            if (closed) {
                throw new IllegalStateException("TrOcrRecognizer is closed");
            }
            try {
                ForwardResult step = session.prefill(image);
                while (true) {
                    float[] logits = step.logits();
                    int token = argmax(logits);
                    if (token == eosTokenId) {
                        break;
                    }
                    tokens[count++] = token;
                    probabilitySum += probability(logits, token);
                    if (count == maxNewTokens) {
                        break;      // the last token is never fed back: its logits would go unused
                    }
                    step = session.decode(token);
                }
            } finally {
                session.resetCache();   // frees the key/value cache now rather than at the next call
            }
        } finally {
            lock.unlock();
        }

        String text = decoder.decode(Arrays.copyOf(tokens, count));
        return new RecognizedText(text, text.isEmpty() ? 0f : (float) (probabilitySum / count));
    }

    @Override
    public void close() {
        lock.lock();
        try {
            closed = true;
            session.close();
        } finally {
            lock.unlock();
        }
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    }

    /** The softmax probability of {@code token}, which holds the largest logit. */
    private static double probability(float[] logits, int token) {
        double max = logits[token];
        double sum = 0;
        for (float logit : logits) {
            sum += Math.exp(logit - max);
        }
        return 1.0 / sum;
    }

    /**
     * A token ID from {@code generation_config.json}. For these models transformers keeps the start and end
     * tokens there and no longer in {@code config.json}.
     */
    private static int tokenId(JsonNode generationConfig, String field) {
        JsonNode id = generationConfig.path(field);
        if (!id.isInt()) {
            throw new ModelLoadException("generation_config.json has no " + field);
        }
        return id.intValue();
    }

    /**
     * HuggingFace's ViT and DeiT image processors, as {@code preprocessor_config.json} configures them: the line
     * is resized to a fixed size without keeping its aspect ratio, as Pillow does, scaled to [0, 1] and normalized
     * per channel. With {@code grayscale}, the line is turned gray first, as Pillow's {@code convert("L")} does.
     */
    private record ImageProcessor(int width, int height, boolean bicubic, float[] mean, float[] std,
                                  boolean grayscale) {

        static ImageProcessor from(JsonNode config, boolean grayscale) {
            JsonNode size = config.path("size");
            int height = size.isInt() ? size.intValue() : size.path("height").asInt();
            int width = size.isInt() ? size.intValue() : size.path("width").asInt();
            if (height < 1 || width < 1) {
                throw new ModelLoadException("preprocessor_config.json has no usable size: " + size);
            }
            int resample = config.path("resample").asInt(PIL_BILINEAR);
            if (resample != PIL_BILINEAR && resample != PIL_BICUBIC) {
                throw new ModelLoadException("preprocessor_config.json asks for resample " + resample
                        + "; only 2 (bilinear) and 3 (bicubic) are supported");
            }
            return new ImageProcessor(width, height, resample == PIL_BICUBIC,
                    channels(config, "image_mean", false), channels(config, "image_std", true), grayscale);
        }

        private static float[] channels(JsonNode config, String field, boolean nonZero) {
            JsonNode values = config.path(field);
            if (!values.isArray() || values.size() != 3) {
                throw new ModelLoadException("preprocessor_config.json needs three values in " + field);
            }
            float[] result = new float[3];
            for (int i = 0; i < 3; i++) {
                JsonNode node = values.get(i);
                if (!node.isNumber()) {
                    throw new ModelLoadException("preprocessor_config.json needs numeric values in " + field);
                }
                float value = (float) node.asDouble();
                if (!Float.isFinite(value)) {
                    throw new ModelLoadException("preprocessor_config.json has non-finite value in " + field);
                }
                if (nonZero && value == 0f) {
                    throw new ModelLoadException("preprocessor_config.json has zero value in " + field);
                }
                result[i] = value;
            }
            return result;
        }

        Tensor pixelValues(BufferedImage image) {
            int[] pixels = PaddleImages.pixels(image);
            if (grayscale) {
                PilImages.toGrayscale(pixels);
            }
            int[] resized = bicubic
                    ? PilImages.resizeBicubic(pixels, image.getWidth(), image.getHeight(), width, height)
                    : PilImages.resizeBilinear(pixels, image.getWidth(), image.getHeight(), width, height);
            int plane = width * height;
            float[] data = new float[3 * plane];
            for (int i = 0; i < plane; i++) {
                int rgb = resized[i];
                data[i] = normalized((rgb >> 16) & 0xFF, 0);
                data[plane + i] = normalized((rgb >> 8) & 0xFF, 1);
                data[2 * plane + i] = normalized(rgb & 0xFF, 2);
            }
            return Tensor.fromFloats(data, new long[]{1, 3, height, width});
        }

        /** In single precision after the rescale, as the HuggingFace processors compute it. */
        private float normalized(int value, int channel) {
            return ((float) (value * RESCALE) - mean[channel]) / std[channel];
        }
    }

    public static class Builder extends AbstractModelBuilder<TrOcrRecognizer, Builder> {

        private TokenizerProvider tokenizerProvider = UnigramTokenizer.provider();
        private int maxNewTokens = DEFAULT_MAX_NEW_TOKENS;
        private boolean grayscale = true;

        public Builder() {
            super(SMALL_HANDWRITTEN_MODEL_ID);
        }

        /**
         * The tokenizer that turns the model's tokens back into text. Defaults to the SentencePiece tokenizer of
         * the small checkpoints ({@link UnigramTokenizer#provider()}, {@code tokenizer.json}); the base and
         * large checkpoints use RoBERTa's byte-level BPE ({@link DecodingBpeTokenizer#provider()},
         * {@code vocab.json} and {@code merges.txt}), which their presets set.
         */
        public Builder tokenizerProvider(TokenizerProvider tokenizerProvider) {
            this.tokenizerProvider = Objects.requireNonNull(tokenizerProvider, "tokenizerProvider");
            return this;
        }

        /**
         * The most tokens one line is read as: reading stops there even if the model has not finished the line.
         * Defaults to 64: a word is one or two tokens, and the longest of 500 lines of the IAM test set takes 25.
         * A larger value is lowered to the decoder's number of positions, with a warning.
         */
        public Builder maxNewTokens(int maxNewTokens) {
            if (maxNewTokens < 1) {
                throw new IllegalArgumentException("maxNewTokens must be at least 1, got " + maxNewTokens);
            }
            this.maxNewTokens = maxNewTokens;
            return this;
        }

        /**
         * Whether a line is turned gray before it is read. Defaults to {@code true}: the checkpoints were
         * fine-tuned on gray scans, and the small ones misread colored ink and tinted paper (a blue pen, a
         * yellowed page) that they read correctly in gray. An image that is already gray is not changed. Turn it
         * off for a model fine-tuned on color images.
         */
        public Builder grayscale(boolean grayscale) {
            this.grayscale = grayscale;
            return this;
        }

        public TrOcrRecognizer build() {
            List<String> required = new ArrayList<>(List.of("encoder_model.onnx", "decoder_model.onnx",
                    "decoder_with_past_model.onnx", "config.json", "generation_config.json",
                    "preprocessor_config.json"));
            required.addAll(tokenizerProvider.requiredFiles());
            return load(required, this::assemble);
        }

        private TrOcrRecognizer assemble(ModelFiles files) {
            JsonNode generationConfig = files.json("generation_config.json");
            int startTokenId = tokenId(generationConfig, "decoder_start_token_id");
            int eosTokenId = tokenId(generationConfig, "eos_token_id");
            ImageProcessor processor = ImageProcessor.from(files.json("preprocessor_config.json"), grayscale);
            TokenDecoder decoder = tokenizerProvider.create(files.directory(), SPECIAL_TOKENS).decoder();

            InferenceSession encoder = files.session("encoder_model.onnx");
            EncoderDecoderSession session = new EncoderDecoderSession(encoder,
                    files.session("decoder_model.onnx"), files.session("decoder_with_past_model.onnx"), startTokenId);
            return new TrOcrRecognizer(session, encoder.inputNames().iterator().next(), processor, decoder,
                    eosTokenId, fitting(files.json("config.json")));
        }

        /**
         * {@code maxNewTokens}, lowered to what the decoder's positions allow, when {@code config.json} gives
         * them: the start token takes one, and every token read but the last another.
         */
        private int fitting(JsonNode config) {
            int positions = config.path("decoder").path("max_position_embeddings").asInt();
            if (positions >= 1 && maxNewTokens > positions) {
                logger.warn("maxNewTokens {} exceeds the {} positions of the decoder; reading stops at {}",
                        maxNewTokens, positions, positions);
                return positions;
            }
            return maxNewTokens;
        }
    }
}
