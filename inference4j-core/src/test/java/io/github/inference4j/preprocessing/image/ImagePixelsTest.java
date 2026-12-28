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

import org.junit.jupiter.api.Test;

import javax.imageio.ImageIO;
import java.awt.Transparency;
import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.awt.image.ComponentColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.IndexColorModel;
import java.awt.image.WritableRaster;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;

import static org.assertj.core.api.Assertions.assertThat;

class ImagePixelsTest {

    @Test
    void grayscaleLevelsAreCopiedIntoTheThreeChannels() {
        BufferedImage gray = new BufferedImage(4, 1, BufferedImage.TYPE_BYTE_GRAY);
        setLevels(gray, 0, 64, 128, 255);

        // getRGB would return 0, 137, 188 and 255: it converts the levels from linear light to sRGB
        assertThat(rgb(gray)).containsExactly(0x000000, 0x404040, 0x808080, 0xFFFFFF);
        assertThat(gray.getRGB(1, 0) & 0xFFFFFF).isEqualTo(0x898989);
    }

    @Test
    void grayscaleFileIsReadAsItsStoredLevels() throws IOException {
        BufferedImage gray = new BufferedImage(4, 1, BufferedImage.TYPE_BYTE_GRAY);
        setLevels(gray, 10, 64, 128, 200);
        ByteArrayOutputStream png = new ByteArrayOutputStream();
        ImageIO.write(gray, "png", png);

        BufferedImage read = ImageIO.read(new ByteArrayInputStream(png.toByteArray()));

        assertThat(read.getType()).isEqualTo(BufferedImage.TYPE_BYTE_GRAY);
        assertThat(rgb(read)).containsExactly(0x0A0A0A, 0x404040, 0x808080, 0xC8C8C8);
    }

    @Test
    void sixteenBitGrayscaleKeepsItsHighByte() {
        BufferedImage gray = new BufferedImage(3, 1, BufferedImage.TYPE_USHORT_GRAY);
        setLevels(gray, 0, 0x40FF, 0xFFFF);

        assertThat(rgb(gray)).containsExactly(0x000000, 0x404040, 0xFFFFFF);
    }

    @Test
    void regionOfAGrayscaleImageIsReadFromItsOwnOrigin() {
        BufferedImage gray = new BufferedImage(4, 2, BufferedImage.TYPE_BYTE_GRAY);
        gray.getRaster().setSamples(0, 0, 4, 2, 0, new int[]{1, 2, 3, 4, 5, 6, 7, 8});

        assertThat(rgb(gray.getSubimage(1, 1, 2, 1))).containsExactly(0x060606, 0x070707);
    }

    @Test
    void colorImagesAreReadAsGetRgbReadsThem() {
        int[] colors = {0x123456, 0xFF0000, 0x00FF00, 0x808080};
        for (int type : new int[]{BufferedImage.TYPE_INT_RGB, BufferedImage.TYPE_INT_ARGB,
                BufferedImage.TYPE_3BYTE_BGR, BufferedImage.TYPE_4BYTE_ABGR}) {
            BufferedImage image = new BufferedImage(4, 1, type);
            for (int x = 0; x < 4; x++) {
                image.setRGB(x, 0, 0xFF000000 | colors[x]);
            }

            assertThat(rgb(image)).as("type " + type).containsExactly(colors);
        }
    }

    @Test
    void paletteImagesAreReadThroughTheirPalette() {
        byte[] levels = {0, (byte) 64, (byte) 200, (byte) 255};
        IndexColorModel palette = new IndexColorModel(2, 4, levels, levels, levels);
        BufferedImage indexed = new BufferedImage(4, 1, BufferedImage.TYPE_BYTE_BINARY, palette);
        indexed.getRaster().setSamples(0, 0, 4, 1, 0, new int[]{0, 1, 2, 3});

        assertThat(rgb(indexed)).containsExactly(0x000000, 0x404040, 0xC8C8C8, 0xFFFFFF);
    }

    @Test
    void subEightBitGrayscaleIsSpreadAcrossByteRange() {
        ColorSpace graySpace = ColorSpace.getInstance(ColorSpace.CS_GRAY);
        ComponentColorModel model = new ComponentColorModel(
                graySpace, new int[]{4}, false, false, Transparency.OPAQUE, DataBuffer.TYPE_BYTE);
        WritableRaster raster = model.createCompatibleWritableRaster(4, 1);
        raster.setSamples(0, 0, 4, 1, 0, new int[]{0, 5, 10, 15});
        BufferedImage gray = new BufferedImage(model, raster, false, null);

        assertThat(rgb(gray)).containsExactly(0x000000, 0x555555, 0xAAAAAA, 0xFFFFFF);
    }

    @Test
    void floatingPointGrayscaleFallsBackToGetRgb() {
        ColorSpace graySpace = ColorSpace.getInstance(ColorSpace.CS_GRAY);

        ComponentColorModel floatModel = new ComponentColorModel(
                graySpace, false, false, Transparency.OPAQUE, DataBuffer.TYPE_FLOAT);
        WritableRaster floatRaster = floatModel.createCompatibleWritableRaster(2, 1);
        floatRaster.setSample(0, 0, 0, 0.25f);
        floatRaster.setSample(1, 0, 0, 0.75f);
        BufferedImage floatGray = new BufferedImage(floatModel, floatRaster, false, null);

        assertThat(ImagePixels.rgb(floatGray))
                .containsExactly(floatGray.getRGB(0, 0, 2, 1, null, 0, 2));
        assertThat(rgb(floatGray)).doesNotContain(0);

        ComponentColorModel doubleModel = new ComponentColorModel(
                graySpace, false, false, Transparency.OPAQUE, DataBuffer.TYPE_DOUBLE);
        WritableRaster doubleRaster = doubleModel.createCompatibleWritableRaster(2, 1);
        doubleRaster.setSample(0, 0, 0, 0.25);
        doubleRaster.setSample(1, 0, 0, 0.75);
        BufferedImage doubleGray = new BufferedImage(doubleModel, doubleRaster, false, null);

        assertThat(ImagePixels.rgb(doubleGray))
                .containsExactly(doubleGray.getRGB(0, 0, 2, 1, null, 0, 2));
        assertThat(rgb(doubleGray)).doesNotContain(0);
    }

    /** The pixels without their alpha bits. */
    private static int[] rgb(BufferedImage image) {
        int[] pixels = ImagePixels.rgb(image);
        for (int i = 0; i < pixels.length; i++) {
            pixels[i] &= 0xFFFFFF;
        }
        return pixels;
    }

    private static void setLevels(BufferedImage gray, int... levels) {
        gray.getRaster().setSamples(0, 0, levels.length, 1, 0, levels);
    }
}
