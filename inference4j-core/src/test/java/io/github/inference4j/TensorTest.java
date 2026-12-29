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

package io.github.inference4j;

import io.github.inference4j.exception.TensorConversionException;
import org.junit.jupiter.api.Test;

import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.ReadOnlyBufferException;
import java.util.concurrent.atomic.AtomicReference;

import static org.assertj.core.api.Assertions.*;

class TensorTest {

    @Test
    void fromFloats_createsWithCorrectShapeAndType() {
        Tensor tensor = Tensor.fromFloats(new float[]{1.0f, 2.0f, 3.0f}, new long[]{1, 3});
        assertThat(tensor.shape()).isEqualTo(new long[]{1, 3});
        assertThat(tensor.type()).isEqualTo(TensorType.FLOAT);
    }

    @Test
    void fromLongs_createsWithCorrectShapeAndType() {
        Tensor tensor = Tensor.fromLongs(new long[]{10, 20, 30}, new long[]{3});
        assertThat(tensor.shape()).isEqualTo(new long[]{3});
        assertThat(tensor.type()).isEqualTo(TensorType.LONG);
    }

    @Test
    void fromFloats_throwsOnShapeMismatch() {
        assertThatThrownBy(() ->
                Tensor.fromFloats(new float[]{1.0f, 2.0f}, new long[]{1, 3}))
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> {
                    assertThat(ex.getMessage()).contains("3");
                    assertThat(ex.getMessage()).contains("2");
                });
    }

    @Test
    void toFloats_returnsDataCopy() {
        float[] original = {1.0f, 2.0f, 3.0f};
        Tensor tensor = Tensor.fromFloats(original, new long[]{3});
        float[] result = tensor.toFloats();
        assertThat(result).isEqualTo(original);
        result[0] = 999f;
        assertThat(tensor.toFloats()).as("should return defensive copy").isEqualTo(new float[]{1.0f, 2.0f, 3.0f});
    }

    @Test
    void toLongs_returnsDataCopy() {
        long[] original = {10, 20, 30};
        Tensor tensor = Tensor.fromLongs(original, new long[]{3});
        long[] result = tensor.toLongs();
        assertThat(result).isEqualTo(original);
        result[0] = 999;
        assertThat(tensor.toLongs()).as("should return defensive copy").isEqualTo(new long[]{10, 20, 30});
    }

    @Test
    void toFloats_throwsOnTypeMismatch() {
        Tensor tensor = Tensor.fromLongs(new long[]{1, 2, 3}, new long[]{3});
        assertThatThrownBy(tensor::toFloats)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> {
                    assertThat(ex.getMessage()).contains("LONG");
                    assertThat(ex.getMessage()).contains("FLOAT");
                });
    }

    @Test
    void toLongs_throwsOnTypeMismatch() {
        Tensor tensor = Tensor.fromFloats(new float[]{1.0f}, new long[]{1});
        assertThatThrownBy(tensor::toLongs)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> {
                    assertThat(ex.getMessage()).contains("FLOAT");
                    assertThat(ex.getMessage()).contains("LONG");
                });
    }

    @Test
    void toFloats2D_reshapesCorrectly() {
        float[] flat = {1f, 2f, 3f, 4f, 5f, 6f};
        Tensor tensor = Tensor.fromFloats(flat, new long[]{2, 3});
        float[][] result = tensor.toFloats2D();
        assertThat(result[0]).isEqualTo(new float[]{1f, 2f, 3f});
        assertThat(result[1]).isEqualTo(new float[]{4f, 5f, 6f});
    }

    @Test
    void toFloats2D_throwsOnNon2DShape() {
        Tensor tensor = Tensor.fromFloats(new float[]{1f, 2f, 3f}, new long[]{3});
        assertThatThrownBy(tensor::toFloats2D)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> assertThat(ex.getMessage()).contains("2D"));
    }

    @Test
    void toFloats3D_reshapesCorrectly() {
        float[] flat = {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f, 11f, 12f};
        Tensor tensor = Tensor.fromFloats(flat, new long[]{2, 2, 3});
        float[][][] result = tensor.toFloats3D();
        assertThat(result[0][0]).isEqualTo(new float[]{1f, 2f, 3f});
        assertThat(result[0][1]).isEqualTo(new float[]{4f, 5f, 6f});
        assertThat(result[1][0]).isEqualTo(new float[]{7f, 8f, 9f});
        assertThat(result[1][1]).isEqualTo(new float[]{10f, 11f, 12f});
    }

    @Test
    void toFloats3D_preservesDimensionOrder() {
        // A [3][1][2] tensor and a [2][1][3] tensor hold the same flat data
        // but must reshape differently — dimension order is not interpreted.
        float[] flat = {1f, 2f, 3f, 4f, 5f, 6f};
        assertThat(Tensor.fromFloats(flat, new long[]{3, 1, 2}).toFloats3D()[2][0])
                .isEqualTo(new float[]{5f, 6f});
        assertThat(Tensor.fromFloats(flat, new long[]{2, 1, 3}).toFloats3D()[1][0])
                .isEqualTo(new float[]{4f, 5f, 6f});
    }

    @Test
    void toFloats3D_composesWithSqueezeForBatchedOutput() {
        // Model outputs carry a leading batch dimension: [1, 2, 3] → [2][3]
        float[] flat = {1f, 2f, 3f, 4f, 5f, 6f};
        Tensor batched = Tensor.fromFloats(flat, new long[]{1, 1, 2, 3});
        float[][][] result = batched.squeeze(0).toFloats3D();
        assertThat(result.length).isEqualTo(1);
        assertThat(result[0].length).isEqualTo(2);
        assertThat(result[0][0].length).isEqualTo(3);
        assertThat(result[0][1]).isEqualTo(new float[]{4f, 5f, 6f});
    }

    @Test
    void toFloats3D_throwsOnNon3DShape() {
        Tensor tensor = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{2, 2});
        assertThatThrownBy(tensor::toFloats3D)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> assertThat(ex.getMessage()).contains("3D"));
    }

    @Test
    void toFloats3D_throwsOnNonFloatTensor() {
        Tensor tensor = Tensor.fromLongs(new long[]{1L, 2L, 3L, 4L}, new long[]{1, 2, 2});
        assertThatThrownBy(tensor::toFloats3D)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> assertThat(ex.getMessage()).contains("FLOAT"));
    }

    @Test
    void shape_returnsDefensiveCopy() {
        long[] shape = {2, 3};
        Tensor tensor = Tensor.fromFloats(new float[6], shape);
        tensor.shape()[0] = 999;
        assertThat(tensor.shape()).isEqualTo(new long[]{2, 3});
    }

    @Test
    void fromFloats_makesDefensiveCopyOfInput() {
        float[] data = {1f, 2f, 3f};
        Tensor tensor = Tensor.fromFloats(data, new long[]{3});
        data[0] = 999f;
        assertThat(tensor.toFloats()).isEqualTo(new float[]{1f, 2f, 3f});
    }

    @Test
    void fromStrings_createsWithCorrectShapeAndType() {
        Tensor tensor = Tensor.fromStrings(new String[]{"hello", "world"}, new long[]{1, 2});
        assertThat(tensor.shape()).isEqualTo(new long[]{1, 2});
        assertThat(tensor.type()).isEqualTo(TensorType.STRING);
    }

    @Test
    void fromStrings_throwsOnShapeMismatch() {
        assertThatThrownBy(() ->
                Tensor.fromStrings(new String[]{"a", "b"}, new long[]{1, 3}))
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> {
                    assertThat(ex.getMessage()).contains("3");
                    assertThat(ex.getMessage()).contains("2");
                });
    }

    @Test
    void toStrings_returnsDataCopy() {
        String[] original = {"hello", "world", "test"};
        Tensor tensor = Tensor.fromStrings(original, new long[]{3});
        String[] result = tensor.toStrings();
        assertThat(result).isEqualTo(original);
        result[0] = "modified";
        assertThat(tensor.toStrings()).as("should return defensive copy").isEqualTo(new String[]{"hello", "world", "test"});
    }

    @Test
    void toStrings_throwsOnTypeMismatch() {
        Tensor tensor = Tensor.fromFloats(new float[]{1.0f}, new long[]{1});
        assertThatThrownBy(tensor::toStrings)
                .isInstanceOf(TensorConversionException.class)
                .satisfies(ex -> {
                    assertThat(ex.getMessage()).contains("FLOAT");
                    assertThat(ex.getMessage()).contains("STRING");
                });
    }

    @Test
    void fromStrings_makesDefensiveCopyOfInput() {
        String[] data = {"hello", "world"};
        Tensor tensor = Tensor.fromStrings(data, new long[]{2});
        data[0] = "modified";
        assertThat(tensor.toStrings()).isEqualTo(new String[]{"hello", "world"});
    }

    @Test
    void fromBooleansCreatesWithCorrectShapeAndType() {
        Tensor tensor = Tensor.fromBooleans(new boolean[]{true, false, true}, new long[]{1, 3});
        assertThat(tensor.shape()).isEqualTo(new long[]{1, 3});
        assertThat(tensor.type()).isEqualTo(TensorType.BOOL);
    }

    @Test
    void fromBooleansThrowsOnShapeMismatch() {
        assertThatThrownBy(() -> Tensor.fromBooleans(new boolean[]{true, false}, new long[]{3}))
                .isInstanceOf(TensorConversionException.class);
    }

    @Test
    void toBooleansReturnsDataCopy() {
        Tensor tensor = Tensor.fromBooleans(new boolean[]{true, false}, new long[]{2});
        boolean[] values = tensor.toBooleans();
        values[0] = false;
        assertThat(tensor.toBooleans()).containsExactly(true, false);
    }

    @Test
    void fromBooleansMakesDefensiveCopyOfInput() {
        boolean[] data = {true, false};
        Tensor tensor = Tensor.fromBooleans(data, new long[]{2});
        data[0] = false;
        assertThat(tensor.toBooleans()).containsExactly(true, false);
    }

    @Test
    void toBooleansThrowsOnTypeMismatch() {
        Tensor tensor = Tensor.fromLongs(new long[]{1}, new long[]{1});
        assertThatThrownBy(tensor::toBooleans)
                .isInstanceOf(TensorConversionException.class)
                .hasMessageContaining("BOOL");
    }

    @Test
    void toLongsThrowsOnBooleanTensor() {
        Tensor tensor = Tensor.fromBooleans(new boolean[]{true}, new long[]{1});
        assertThatThrownBy(tensor::toLongs).isInstanceOf(TensorConversionException.class);
    }

    @Test
    void booleanTensorSqueezeAndSlice() {
        // shape [1, 2, 3]: rows {T,F,T} and {F,F,T}
        Tensor tensor = Tensor.fromBooleans(
                new boolean[]{true, false, true, false, false, true}, new long[]{1, 2, 3});

        Tensor squeezed = tensor.squeeze(0);
        assertThat(squeezed.shape()).isEqualTo(new long[]{2, 3});

        Tensor secondRow = squeezed.slice(0, 1);
        assertThat(secondRow.type()).isEqualTo(TensorType.BOOL);
        assertThat(secondRow.shape()).isEqualTo(new long[]{3});
        assertThat(secondRow.toBooleans()).containsExactly(false, false, true);
    }

    @Test
    void wrapOwnedFactoriesShareArrayWithoutDefensiveClone() {
        float[] floats = {1f, 2f, 3f};
        Tensor ft = Tensor.wrapOwnedFloats(floats, new long[]{1, 3});
        assertThat(ft.rawData()).isSameAs(floats);

        long[] longs = {4L, 5L};
        Tensor lt = Tensor.wrapOwnedLongs(longs, new long[]{2});
        assertThat(lt.rawData()).isSameAs(longs);

        short[] fp16 = {Tensor.float32ToFp16(2.0f)};
        Tensor ht = Tensor.wrapOwnedFloat16(fp16, new long[]{1});
        assertThat(ht.rawData()).isSameAs(fp16);

        boolean[] bools = {true, false};
        Tensor bt = Tensor.wrapOwnedBooleans(bools, new long[]{2});
        assertThat(bt.rawData()).isSameAs(bools);

        String[] strings = {"a", "b"};
        Tensor st = Tensor.wrapOwnedStrings(strings, new long[]{2});
        assertThat(st.rawData()).isSameAs(strings);
    }

    @Test
    void fromRangeFactoriesCopyOnlyRequestedSlice() {
        float[] fSrc = {0f, 1f, 2f, 3f, 4f};
        Tensor ft = Tensor.fromFloats(fSrc, 1, 3, new long[]{1, 3});
        fSrc[2] = 99f;
        assertThat(ft.toFloats()).containsExactly(1f, 2f, 3f);

        long[] lSrc = {10L, 20L, 30L, 40L};
        Tensor lt = Tensor.fromLongs(lSrc, 2, 2, new long[]{2});
        lSrc[2] = 999L;
        assertThat(lt.toLongs()).containsExactly(30L, 40L);
    }

    @Test
    void floatWriterBuildsImmutableTensorAndRejectsReuseOrOtherThreads() throws Exception {
        Tensor.FloatWriter writer = Tensor.floatWriter(2, 2);
        writer.fill(1.0f);
        writer.set(0, 5.0f);
        writer.put(2, new float[]{9.0f, 3.0f, 4.0f}, 1, 2);
        assertThat(writer.length()).isEqualTo(4);

        AtomicReference<Throwable> otherThreadError = new AtomicReference<>();
        Thread t = new Thread(() -> {
            try {
                writer.set(0, 99f);
            } catch (Throwable ex) {
                otherThreadError.set(ex);
            }
        });
        t.start();
        t.join();
        assertThat(otherThreadError.get()).isInstanceOf(IllegalStateException.class);

        Tensor built = writer.build();
        assertThat(built.toFloats()).containsExactly(5.0f, 1.0f, 3.0f, 4.0f);
        assertThatThrownBy(() -> writer.set(0, 0f)).isInstanceOf(IllegalStateException.class);
        assertThatThrownBy(writer::build).isInstanceOf(IllegalStateException.class);
    }

    @Test
    void readOnlyBuffersHaveIndependentCursorsAndRejectMutation() {
        Tensor ft = Tensor.fromFloats(new float[]{1f, 2f, 3f}, new long[]{3});
        FloatBuffer b1 = ft.asFloatBuffer();
        FloatBuffer b2 = ft.asFloatBuffer();
        assertThat(b1.get()).isEqualTo(1f);
        assertThat(b2.get(0)).isEqualTo(1f);
        assertThat(b2.position()).isZero();
        assertThatThrownBy(() -> b1.put(0, 9f)).isInstanceOf(ReadOnlyBufferException.class);
        assertThat(ft.floatAt(1)).isEqualTo(2f);
        assertThat(ft.length()).isEqualTo(3);

        Tensor fp16 = Tensor.fromFloat16(new short[]{Tensor.float32ToFp16(1.5f), Tensor.float32ToFp16(-2.0f)}, new long[]{2});
        assertThat(fp16.asFloatBuffer().get(0)).isEqualTo(1.5f);
        assertThat(fp16.floatAt(1)).isEqualTo(-2.0f);

        Tensor lt = Tensor.fromLongs(new long[]{7L, 8L}, new long[]{2});
        LongBuffer lb = lt.asLongBuffer();
        assertThat(lb.get(1)).isEqualTo(8L);
        assertThatThrownBy(() -> lb.put(0, 1L)).isInstanceOf(ReadOnlyBufferException.class);
        assertThat(lt.longAt(0)).isEqualTo(7L);

        Tensor bt = Tensor.fromBooleans(new boolean[]{true, false}, new long[]{2});
        assertThat(bt.booleanAt(0)).isTrue();
        assertThat(bt.booleanAt(1)).isFalse();
    }

    @Test
    void sliceOnSizeOneAxisPreservesValuesWithoutExtraCopy() {
        Tensor t = Tensor.fromFloats(new float[]{1f, 2f, 3f}, new long[]{1, 1, 3});
        Tensor s = t.slice(0, 0).slice(0, -1);
        assertThat(s.shape()).isEqualTo(new long[]{3});
        assertThat(s.rawData()).isSameAs(t.rawData());
        assertThat(s.toFloats()).containsExactly(1f, 2f, 3f);
    }

    @Test
    void validateShapeRejectsNegativeAndOverflowingDimensions() {
        assertThatThrownBy(() -> Tensor.fromFloats(new float[0], new long[]{-1, 0}))
                .isInstanceOf(TensorConversionException.class);
        assertThatThrownBy(() -> Tensor.fromFloats(new float[0], new long[]{100_000, 100_000}))
                .isInstanceOf(TensorConversionException.class);
        assertThatThrownBy(() -> Tensor.fromFloats(new float[0], new long[]{0, (1L << 32) + 1}))
                .isInstanceOf(TensorConversionException.class);
    }

    @Test
    void readOnlyViewsAndElementGettersRejectWrongTypesAndHandleEdgeSlices() {
        Tensor longs = Tensor.fromLongs(new long[]{1L, 2L}, new long[]{2});
        assertThatThrownBy(longs::asFloatBuffer).isInstanceOf(TensorConversionException.class);
        assertThatThrownBy(() -> longs.floatAt(0)).isInstanceOf(TensorConversionException.class);
        assertThatThrownBy(() -> longs.booleanAt(0)).isInstanceOf(TensorConversionException.class);

        Tensor floats = Tensor.fromFloats(new float[]{42f}, new long[]{1});
        assertThatThrownBy(floats::asLongBuffer).isInstanceOf(TensorConversionException.class);
        assertThatThrownBy(() -> floats.longAt(0)).isInstanceOf(TensorConversionException.class);

        Tensor scalar = floats.slice(0, 0);
        assertThat(scalar.shape()).isEmpty();
        assertThat(scalar.rawData()).isSameAs(floats.rawData());

        Tensor mid = Tensor.fromFloats(new float[]{1f, 2f, 3f, 4f}, new long[]{2, 1, 2});
        Tensor squeezed = mid.slice(1, 0);
        assertThat(squeezed.shape()).isEqualTo(new long[]{2, 2});
        assertThat(squeezed.rawData()).isSameAs(mid.rawData());
        assertThatThrownBy(() -> mid.slice(1, -2)).isInstanceOf(TensorConversionException.class);
    }
}
