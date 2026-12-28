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

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Expected pixels come from Pillow 13.0: {@code Image.fromarray(src, "RGB").resize((width, height), resample)}
 * for the resizes.
 */
class PilImagesTest {

    private static final int[] SMALL = {
            0x5664B6, 0xB583F9, 0xBFA8C5, 0x21A6BC, 0x539CDC,
            0x789E6B, 0xE3E412, 0x3EFE6E, 0xE226E1, 0x24E036,
            0x6867E0, 0xE4387D, 0x335F67, 0x1405D7, 0x7042F2,
            0xAF2496, 0xCBB0BD, 0x367C48, 0xABEB93, 0x52A70A};

    private static final int[] LARGE = {
            0x8794C6, 0xD77411, 0x6FEAB2, 0x74B982, 0xD86266, 0xF4247A, 0xAA696F, 0x0A400E,
            0x7FDFAE, 0xDED5A2, 0xA3BE0B, 0xC0A558, 0x05FAEE, 0x5A3421, 0xD2D149, 0x1F2079,
            0x1086D1, 0xB29719, 0x136751, 0xF7931B, 0x4047A4, 0xB98C29, 0x494079, 0x7FDEA1,
            0x3FC16C, 0xFAEB80, 0x046881, 0x8DF60B, 0xDEA10A, 0x87DE81, 0xB94FA5, 0x39F34D,
            0x6FE533, 0x060C8D, 0xF39D1B, 0x5D33FE, 0xB5289B, 0x0FD079, 0x56F74F, 0x30F047,
            0xFF3C88, 0x891ABC, 0x8F29B1, 0xFF32FD, 0x6C2A48, 0x75A361, 0x2A4BDA, 0xF712C2};

    @Test
    void bicubicEnlargementMatchesPillow() {
        int[] expected = {
                0x4D5EB5, 0x7869DC, 0xB57FFF, 0xD299DF, 0x96AAC0, 0x19AEB8, 0x33A1D4, 0x5B96EA,
                0x607F8C, 0x929788, 0xCBBD87, 0x99D692, 0x82BBAE, 0x8A6DCE, 0x589DA3, 0x33CB7D,
                0x6F977C, 0xACB049, 0xE3D611, 0x5DF044, 0x59B196, 0xD11BE3, 0x757D8A, 0x1EDD3B,
                0x5D75DD, 0xA25EAB, 0xE34766, 0x696B5C, 0x1F5188, 0x2400D8, 0x4D28E9, 0x6D56E8,
                0x873DC1, 0xB252B9, 0xD36EA1, 0x606864, 0x316B6B, 0x567DB0, 0x61759A, 0x666D7F,
                0xB2158D, 0xC45FAA, 0xC4BABE, 0x568A64, 0x519E55, 0xB3F890, 0x7ED239, 0x49A800};

        assertThat(PilImages.resizeBicubic(SMALL, 5, 4, 8, 6)).containsExactly(expected);
    }

    @Test
    void bicubicReductionMatchesPillow() {
        int[] expected = {
                0xA3AE7A, 0xA5967E, 0x8A4A50,
                0x99B971, 0x779C67, 0x6D7762,
                0x66A26A, 0x949638, 0x84957C,
                0x6C9160, 0x8C7A7F, 0x52D961,
                0xAC30A2, 0x9940A1, 0x6E689C};

        assertThat(PilImages.resizeBicubic(LARGE, 8, 6, 3, 5)).containsExactly(expected);
    }

    @Test
    void bilinearEnlargementMatchesPillow() {
        int[] expected = {
                0x5664B6, 0x8072D3, 0xB685F6, 0xBC9CD5, 0x8EA7C2, 0x2BA6BD, 0x3DA0CE, 0x539CDC,
                0x678191, 0x94988C, 0xC8B687, 0x97C993, 0x80B1AA, 0x826DCC, 0x5A98A8, 0x3CBE89,
                0x75957F, 0xA5AB57, 0xD9C929, 0x71DB56, 0x65A791, 0xB82DD8, 0x6F7E92, 0x31C655,
                0x6B70CC, 0xA064A2, 0xD9576B, 0x6B6E69, 0x35578B, 0x3612D2, 0x5038D5, 0x635CD3,
                0x8C46BB, 0xAD5AAE, 0xCE7499, 0x68706E, 0x427175, 0x5D78AF, 0x617696, 0x61757E,
                0xAF2496, 0xBB61A7, 0xC2ADB6, 0x658C6D, 0x5B9F5F, 0xA4E48E, 0x79C546, 0x52A70A};

        assertThat(PilImages.resizeBilinear(SMALL, 5, 4, 8, 6)).containsExactly(expected);
    }

    @Test
    void bilinearReductionMatchesPillow() {
        int[] expected = {
                0xA3A976, 0x9F937B, 0x8A5656,
                0x96B571, 0x799B67, 0x727D64,
                0x72A467, 0x8D9746, 0x7F9476,
                0x6E8D67, 0x888078, 0x5CC866,
                0xA4389E, 0x9A479C, 0x706B9A};

        assertThat(PilImages.resizeBilinear(LARGE, 8, 6, 3, 5)).containsExactly(expected);
    }

    @Test
    void grayscaleMatchesPillow() {
        // Image.fromarray(pixels, "RGB").convert("L")
        int[] pixels = {0x0000FF, 0xFFFF00, 0xFF0000, 0x00FF00, 0x1C224E, 0xFAF8F2, 0x808080, 0x010203,
                0xFFFFFF, 0x000000, 0xC80D61};

        PilImages.toGrayscale(pixels);

        assertThat(pixels).containsExactly(gray(29), gray(226), gray(76), gray(150), gray(37), gray(248), gray(128),
                gray(2), gray(255), gray(0), gray(78));
    }

    @Test
    void resizingToTheSameSizeCopiesThePixels() {
        int[] same = PilImages.resizeBicubic(SMALL, 5, 4, 5, 4);

        assertThat(same).containsExactly(SMALL).isNotSameAs(SMALL);
    }

    private static int gray(int value) {
        return (value << 16) | (value << 8) | value;
    }
}
