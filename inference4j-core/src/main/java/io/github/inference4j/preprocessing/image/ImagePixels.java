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

package io.github.inference4j.preprocessing.image;

import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.ComponentColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.Raster;

/**
 * Reads the pixels of an image as packed RGB, with the values a model expects.
 *
 * <p>{@link BufferedImage#getRGB(int, int)} is not that for a grayscale image, which is what {@code ImageIO}
 * returns for a gray PNG or JPEG, such as a scanned page. Java takes its gray levels for linear light and
 * converts them to sRGB, so a level of 64 comes back as 137 and 128 as 188: the image turns pale. Pillow, OpenCV
 * and the pipelines models are trained with copy the stored level into the three channels instead, and so does
 * {@link #rgb(BufferedImage)}. Images of any other kind are read with {@code getRGB}.
 */
public final class ImagePixels {

    private ImagePixels() {
    }

    /**
     * The pixels of an image, row by row, each packed as {@code 0xRRGGBB} in the low 24 bits.
     *
     * @param image an image of any type
     * @return {@code width * height} pixels; the alpha bits are those of {@code getRGB}, or opaque for a
     *         grayscale image
     */
    public static int[] rgb(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        if (!isGrayscale(image)) {
            return image.getRGB(0, 0, width, height, null, 0, width);
        }
        Raster raster = image.getRaster();
        int[] levels = raster.getSamples(raster.getMinX(), raster.getMinY(), width, height, 0, (int[]) null);
        int bits = image.getColorModel().getComponentSize(0);
        int[] pixels = new int[levels.length];
        for (int i = 0; i < levels.length; i++) {
            // 16-bit levels keep their high byte, as OpenCV reads them; fewer than 8 bits are spread over 0-255
            int level = bits >= 8 ? levels[i] >>> (bits - 8) : levels[i] * 255 / ((1 << bits) - 1);
            level = Math.min(255, Math.max(0, level));
            pixels[i] = 0xFF000000 | (level << 16) | (level << 8) | level;
        }
        return pixels;
    }

    /** Whether the image stores unsigned integer gray levels rather than colors, floats or palette indexes. */
    private static boolean isGrayscale(BufferedImage image) {
        ColorModel model = image.getColorModel();
        if (!(model instanceof ComponentColorModel)
                || model.getColorSpace().getType() != ColorSpace.TYPE_GRAY) {
            return false;
        }
        int transferType = model.getTransferType();
        return transferType == DataBuffer.TYPE_BYTE || transferType == DataBuffer.TYPE_USHORT;
    }
}
