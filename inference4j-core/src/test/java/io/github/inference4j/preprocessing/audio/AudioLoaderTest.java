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

package io.github.inference4j.preprocessing.audio;

import io.github.inference4j.exception.InferenceException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

class AudioLoaderTest {

    private static final byte[] PCM_SUBFORMAT_GUID = {
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            (byte) 0x80, 0x00, 0x00, (byte) 0xAA, 0x00, 0x38, (byte) 0x9B, 0x71
    };

    private static final byte[] FLOAT_SUBFORMAT_GUID = {
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            (byte) 0x80, 0x00, 0x00, (byte) 0xAA, 0x00, 0x38, (byte) 0x9B, 0x71
    };

    @TempDir
    Path tempDir;

    @Test
    void toMonoFloat32_16bitMono_littleEndian() {
        // Two samples: 0 and max positive (32767)
        byte[] raw = {
                0x00, 0x00,             // sample 0 → 0.0
                (byte) 0xFF, 0x7F       // sample 1 → 32767/32768 ≈ 1.0
        };

        float[] result = AudioLoader.toMonoFloat32(raw, 1, 16, false);

        assertThat(result).hasSize(2);
        assertThat(result[0]).isCloseTo(0.0f, within(1e-5f));
        assertThat(result[1]).isCloseTo(32767f / 32768f, within(1e-5f));
    }

    @Test
    void toMonoFloat32_16bitMono_bigEndian() {
        // Sample: 256 big-endian → 0x01, 0x00
        byte[] raw = {0x01, 0x00};

        float[] result = AudioLoader.toMonoFloat32(raw, 1, 16, true);

        assertThat(result).hasSize(1);
        assertThat(result[0]).isCloseTo(256f / 32768f, within(1e-5f));
    }

    @Test
    void toMonoFloat32_16bitStereo_averagesChannels() {
        // Frame: left=16384 (0x00, 0x40), right=0 (0x00, 0x00)
        // Average: 8192/32768 = 0.25
        byte[] raw = {
                0x00, 0x40,   // left = 16384
                0x00, 0x00    // right = 0
        };

        float[] result = AudioLoader.toMonoFloat32(raw, 2, 16, false);

        assertThat(result).hasSize(1);
        assertThat(result[0]).isCloseTo(0.25f, within(1e-5f));
    }

    @Test
    void toMonoFloat32_8bitMono() {
        // 8-bit unsigned: 128 → 0.0, 255 → ~1.0, 0 → ~-1.0
        byte[] raw = {(byte) 128, (byte) 255, 0};

        float[] result = AudioLoader.toMonoFloat32(raw, 1, 8, false);

        assertThat(result).hasSize(3);
        assertThat(result[0]).isCloseTo(0.0f, within(1e-5f));
        assertThat(result[1]).isCloseTo(127f / 128f, within(1e-5f));
        assertThat(result[2]).isCloseTo(-1.0f, within(1e-5f));
    }

    @Test
    void toMonoFloat32_negativeValues() {
        // -1 in 16-bit little-endian: 0xFF, 0xFF
        byte[] raw = {(byte) 0xFF, (byte) 0xFF};

        float[] result = AudioLoader.toMonoFloat32(raw, 1, 16, false);

        assertThat(result).hasSize(1);
        assertThat(result[0]).isCloseTo(-1f / 32768f, within(1e-5f));
    }

    @Test
    void load16BitMonoLittleEndianWav() throws IOException {
        byte[] pcm = pcm16Le(0, 16384, -16384, 32767, -32768);
        Path file = writeWav("mono16.wav", buildWav(fmtChunk(1, 1, 16000, 16), dataChunk(pcm)));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(16000);
        assertThat(loaded.samples()).containsExactly(
                new float[]{0f, 0.5f, -0.5f, 32767f / 32768f, -1.0f},
                within(1e-5f));
    }

    @Test
    void load16BitStereoWavAveragesChannels() throws IOException {
        byte[] pcm = pcm16Le(16384, 0, -16384, 16384, 8192, 8192);
        Path file = writeWav("stereo16.wav", buildWav(fmtChunk(1, 2, 44100, 16), dataChunk(pcm)));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(44100);
        assertThat(loaded.samples()).containsExactly(new float[]{0.25f, 0.0f, 0.25f}, within(1e-5f));
    }

    @Test
    void load8BitMonoAndStereoWav() throws IOException {
        byte[] monoPcm = {0, (byte) 128, (byte) 255};
        Path monoFile = writeWav("mono8.wav", buildWav(fmtChunk(1, 1, 8000, 8), dataChunk(monoPcm)));
        AudioData monoLoaded = AudioLoader.load(monoFile);

        assertThat(monoLoaded.sampleRate()).isEqualTo(8000);
        assertThat(monoLoaded.samples()).containsExactly(new float[]{-1.0f, 0.0f, 127f / 128f}, within(1e-5f));

        byte[] stereoPcm = {(byte) 192, (byte) 128, 0, (byte) 255};
        Path stereoFile = writeWav("stereo8.wav", buildWav(fmtChunk(1, 2, 22050, 8), dataChunk(stereoPcm)));
        AudioData stereoLoaded = AudioLoader.load(stereoFile);

        assertThat(stereoLoaded.sampleRate()).isEqualTo(22050);
        assertThat(stereoLoaded.samples()).containsExactly(
                new float[]{0.25f, (-1.0f + 127f / 128f) / 2f},
                within(1e-5f));
    }

    @Test
    void loadEmptyDataChunkWav() throws IOException {
        Path file = writeWav("empty.wav", buildWav(fmtChunk(1, 1, 16000, 16), dataChunk(new byte[0])));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(16000);
        assertThat(loaded.samples()).isEmpty();
    }

    @Test
    void loadWavWithExtraChunksAndOddChunkPadding() throws IOException {
        byte[] pcm = pcm16Le(8192, -8192);
        byte[] wav = buildWav(
                chunk("JUNK", new byte[]{1, 2, 3, 4, 5}), // odd size: must skip 1 pad byte
                fmtChunk(1, 1, 16000, 16),
                chunk("LIST", new byte[26]),
                chunk("fact", new byte[]{2, 0, 0, 0}),
                dataChunk(pcm),
                chunk("id3 ", new byte[]{9, 8, 7}));
        Path file = writeWav("metadata.wav", wav);

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(16000);
        assertThat(loaded.samples()).containsExactly(new float[]{0.25f, -0.25f}, within(1e-5f));
    }

    @Test
    void loadWavWithDataBeforeFmtChunk() throws IOException {
        byte[] pcm = pcm16Le(16384, -16384);
        Path file = writeWav("reordered.wav", buildWav(dataChunk(pcm), fmtChunk(1, 1, 24000, 16)));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(24000);
        assertThat(loaded.samples()).containsExactly(new float[]{0.5f, -0.5f}, within(1e-5f));
    }

    @Test
    void loadWaveFormatExtensiblePcmWav() throws IOException {
        byte[] pcm = pcm16Le(8192, 16384);
        Path file = writeWav("extensible.wav", buildWav(
                extensibleFmtChunk(1, 48000, 16, PCM_SUBFORMAT_GUID),
                dataChunk(pcm)));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(48000);
        assertThat(loaded.samples()).containsExactly(new float[]{0.25f, 0.5f}, within(1e-5f));
    }

    @Test
    void loadRoundTripsAudioWriterOutput() throws IOException {
        float[] samples = {0.0f, 0.25f, -0.5f, 1.0f, -1.0f};
        Path file = tempDir.resolve("roundtrip.wav");
        AudioWriter.write(new AudioData(samples, 24000), file);

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(24000);
        assertThat(loaded.samples()).containsExactly(samples, within(2.0f / 32768f));
    }

    @Test
    void loadRejectsNonRiffFile() throws IOException {
        Path file = writeWav("not-wav.ogg", "OggS0123456789abcdef".getBytes(StandardCharsets.US_ASCII));

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("RIFF/WAVE");
    }

    @Test
    void loadRejectsTruncatedHeader() throws IOException {
        Path file = writeWav("short.wav", "RIFF1234".getBytes(StandardCharsets.US_ASCII));

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("too short");
    }

    @Test
    void loadRejectsMissingFmtChunk() throws IOException {
        Path file = writeWav("no-fmt.wav", buildWav(dataChunk(pcm16Le(0, 0))));

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("fmt");
    }

    @Test
    void loadRejectsMissingDataChunk() throws IOException {
        Path file = writeWav("no-data.wav", buildWav(fmtChunk(1, 1, 16000, 16)));

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("data");
    }

    @Test
    void loadRejectsTruncatedFmtChunk() throws IOException {
        Path tooSmallFmt = writeWav("small-fmt.wav", buildWav(chunk("fmt ", new byte[12]), dataChunk(new byte[4])));
        assertThatThrownBy(() -> AudioLoader.load(tooSmallFmt))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("fmt chunk size");

        ByteBuffer badHeader = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
        badHeader.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        badHeader.putInt(12);
        badHeader.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        badHeader.put("fmt ".getBytes(StandardCharsets.US_ASCII));
        badHeader.putInt(64);
        Path truncatedFmt = writeWav("truncated-fmt.wav", badHeader.array());
        assertThatThrownBy(() -> AudioLoader.load(truncatedFmt))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Truncated");
    }

    @Test
    void loadStreamsAcrossMultipleReadBufferIterations() throws IOException {
        int numFrames = 40_000; // 80,000 bytes > 65,536-byte buffer, non-multiple of buffer size
        int[] samples = new int[numFrames];
        for (int i = 0; i < numFrames; i++) {
            samples[i] = (i % 2000) - 1000;
        }
        Path file = writeWav("large.wav", buildWav(fmtChunk(1, 1, 16000, 16), dataChunk(pcm16Le(samples))));

        AudioData loaded = AudioLoader.load(file);

        assertThat(loaded.sampleRate()).isEqualTo(16000);
        assertThat(loaded.samples()).hasSize(numFrames);
        assertThat(loaded.samples()[0]).isCloseTo(-1000f / 32768f, within(1e-6f));
        assertThat(loaded.samples()[32768]).isCloseTo(samples[32768] / 32768f, within(1e-6f));
        assertThat(loaded.samples()[numFrames - 1]).isCloseTo(samples[numFrames - 1] / 32768f, within(1e-6f));
    }

    @Test
    void loadHandlesOddTrailingChunkWithoutPadByteAtEof() throws IOException {
        byte[] pcm = pcm16Le(8192, -8192);
        byte[] unpaddedTail = ByteBuffer.allocate(11).order(ByteOrder.LITTLE_ENDIAN)
                .put("id3 ".getBytes(StandardCharsets.US_ASCII))
                .putInt(3)
                .put(new byte[]{1, 2, 3})
                .array();
        // Put unpadded chunk after fmt/data; also verify unpadded odd chunk before data wouldn't overflow
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(buildWav(fmtChunk(1, 1, 16000, 16)));
        out.write(unpaddedTail);
        Path file = writeWav("unpadded-eof.wav", out.toByteArray());

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("data");

        Path validWithTail = writeWav("valid-unpadded-eof.wav",
                concat(buildWav(fmtChunk(1, 1, 16000, 16), dataChunk(pcm)), unpaddedTail));
        AudioData loaded = AudioLoader.load(validWithTail);
        assertThat(loaded.samples()).containsExactly(new float[]{0.25f, -0.25f}, within(1e-5f));
    }

    @Test
    void loadRejectsNullPath() {
        assertThatThrownBy(() -> AudioLoader.load(null))
                .isInstanceOf(NullPointerException.class);
    }

    @Test
    void loadRejectsTruncatedDataChunkWithoutOom() throws IOException {
        for (int badSize : new int[]{0x7FFFFFFF, 0xFFFFFFFF}) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            out.write(buildWav(fmtChunk(1, 1, 16000, 16)));
            ByteBuffer badDataHeader = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
            badDataHeader.put("data".getBytes(StandardCharsets.US_ASCII));
            badDataHeader.putInt(badSize);
            badDataHeader.putInt(0);
            out.write(badDataHeader.array());
            Path file = writeWav("truncated-data-" + Integer.toHexString(badSize) + ".wav", out.toByteArray());

            assertThatThrownBy(() -> AudioLoader.load(file))
                    .isInstanceOf(InferenceException.class)
                    .hasMessageContaining("Truncated");
        }
    }

    @Test
    void loadRejectsUnsupportedAudioFormat() throws IOException {
        Path floatWav = writeWav("float.wav", buildWav(fmtChunk(3, 1, 16000, 32), dataChunk(new byte[16])));
        assertThatThrownBy(() -> AudioLoader.load(floatWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0x3");

        Path ulawWav = writeWav("ulaw.wav", buildWav(fmtChunk(7, 1, 8000, 8), dataChunk(new byte[16])));
        assertThatThrownBy(() -> AudioLoader.load(ulawWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0x7");

        Path extFloatWav = writeWav("ext-float.wav", buildWav(
                extensibleFmtChunk(1, 16000, 16, FLOAT_SUBFORMAT_GUID),
                dataChunk(new byte[16])));
        assertThatThrownBy(() -> AudioLoader.load(extFloatWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0xfffe");

        // WAVE_FORMAT_EXTENSIBLE with chunkSize < 40
        Path shortExtWav = writeWav("ext-short.wav", buildWav(
                fmtChunk(0xFFFE, 1, 16000, 16),
                dataChunk(new byte[16])));
        assertThatThrownBy(() -> AudioLoader.load(shortExtWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0xfffe");

        // WAVE_FORMAT_EXTENSIBLE with cbSize < 22
        ByteBuffer smallCbBody = ByteBuffer.allocate(40).order(ByteOrder.LITTLE_ENDIAN);
        smallCbBody.putShort((short) 0xFFFE);
        smallCbBody.putShort((short) 1);
        smallCbBody.putInt(16000);
        smallCbBody.putInt(32000);
        smallCbBody.putShort((short) 2);
        smallCbBody.putShort((short) 16);
        smallCbBody.putShort((short) 20);
        smallCbBody.putShort((short) 16);
        smallCbBody.putInt(0);
        smallCbBody.put(PCM_SUBFORMAT_GUID);
        Path smallCbWav = writeWav("ext-small-cb.wav", buildWav(chunk("fmt ", smallCbBody.array()), dataChunk(new byte[4])));
        assertThatThrownBy(() -> AudioLoader.load(smallCbWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0xfffe");

        // WAVE_FORMAT_EXTENSIBLE with cbSize > chunkSize - 18
        ByteBuffer oversizedCbBody = ByteBuffer.wrap(smallCbBody.array().clone()).order(ByteOrder.LITTLE_ENDIAN);
        oversizedCbBody.putShort(16, (short) 24);
        Path oversizedCbWav = writeWav("ext-big-cb.wav",
                buildWav(chunk("fmt ", oversizedCbBody.array()), dataChunk(new byte[4])));
        assertThatThrownBy(() -> AudioLoader.load(oversizedCbWav))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Unsupported audio format")
                .hasMessageContaining("0xfffe");
    }

    @Test
    void loadRejectsInvalidBlockAlign() throws IOException {
        ByteBuffer body = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        body.putShort((short) 1);
        body.putShort((short) 2);
        body.putInt(16000);
        body.putInt(16000 * 6);
        body.putShort((short) 6); // expected 4 for 2ch 16-bit PCM
        body.putShort((short) 16);
        Path file = writeWav("bad-block-align.wav", buildWav(chunk("fmt ", body.array()), dataChunk(new byte[12])));

        assertThatThrownBy(() -> AudioLoader.load(file))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("block align");
    }

    @Test
    void loadRejectsUnsupportedBitDepth() throws IOException {
        Path pcm24 = writeWav("pcm24.wav", buildWav(fmtChunk(1, 1, 16000, 24), dataChunk(new byte[6])));
        assertThatThrownBy(() -> AudioLoader.load(pcm24))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("24 bits");

        Path pcm32 = writeWav("pcm32.wav", buildWav(fmtChunk(1, 1, 16000, 32), dataChunk(new byte[8])));
        assertThatThrownBy(() -> AudioLoader.load(pcm32))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("32 bits");
    }

    @Test
    void loadRejectsInvalidHeaderValues() throws IOException {
        Path zeroChannels = writeWav("zero-ch.wav", buildWav(fmtChunk(1, 0, 16000, 16), dataChunk(new byte[4])));
        assertThatThrownBy(() -> AudioLoader.load(zeroChannels))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("channel count");

        Path zeroRate = writeWav("zero-rate.wav", buildWav(fmtChunk(1, 1, 0, 16), dataChunk(new byte[4])));
        assertThatThrownBy(() -> AudioLoader.load(zeroRate))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("sample rate");
    }

    @Test
    void loadRejectsMissingFile() {
        Path missing = tempDir.resolve("does-not-exist.wav");

        assertThatThrownBy(() -> AudioLoader.load(missing))
                .isInstanceOf(InferenceException.class)
                .hasMessageContaining("Failed to read");
    }

    private Path writeWav(String name, byte[] bytes) throws IOException {
        Path file = tempDir.resolve(name);
        Files.write(file, bytes);
        return file;
    }

    private static byte[] buildWav(byte[]... chunks) throws IOException {
        int payloadSize = 4; // "WAVE"
        for (byte[] chunk : chunks) {
            payloadSize += chunk.length;
        }
        ByteArrayOutputStream out = new ByteArrayOutputStream(8 + payloadSize);
        ByteBuffer header = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
        header.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        header.putInt(payloadSize);
        header.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        out.write(header.array());
        for (byte[] chunk : chunks) {
            out.write(chunk);
        }
        return out.toByteArray();
    }

    private static byte[] fmtChunk(int audioFormat, int channels, int sampleRate, int bitsPerSample) {
        ByteBuffer body = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        int blockAlign = channels * (bitsPerSample / 8);
        body.putShort((short) audioFormat);
        body.putShort((short) channels);
        body.putInt(sampleRate);
        body.putInt(sampleRate * blockAlign);
        body.putShort((short) blockAlign);
        body.putShort((short) bitsPerSample);
        return chunk("fmt ", body.array());
    }

    private static byte[] extensibleFmtChunk(int channels, int sampleRate, int bitsPerSample, byte[] subFormatGuid) {
        ByteBuffer body = ByteBuffer.allocate(40).order(ByteOrder.LITTLE_ENDIAN);
        int blockAlign = channels * (bitsPerSample / 8);
        body.putShort((short) 0xFFFE);
        body.putShort((short) channels);
        body.putInt(sampleRate);
        body.putInt(sampleRate * blockAlign);
        body.putShort((short) blockAlign);
        body.putShort((short) bitsPerSample);
        body.putShort((short) 22);
        body.putShort((short) bitsPerSample);
        body.putInt(0); // channel mask
        body.put(subFormatGuid);
        return chunk("fmt ", body.array());
    }

    private static byte[] dataChunk(byte[] pcm) {
        return chunk("data", pcm);
    }

    private static byte[] chunk(String id, byte[] body) {
        int pad = body.length & 1;
        ByteBuffer buffer = ByteBuffer.allocate(8 + body.length + pad).order(ByteOrder.LITTLE_ENDIAN);
        buffer.put(id.getBytes(StandardCharsets.US_ASCII));
        buffer.putInt(body.length);
        buffer.put(body);
        if (pad == 1) {
            buffer.put((byte) 0);
        }
        return buffer.array();
    }

    private static byte[] concat(byte[] first, byte[] second) {
        byte[] out = new byte[first.length + second.length];
        System.arraycopy(first, 0, out, 0, first.length);
        System.arraycopy(second, 0, out, first.length, second.length);
        return out;
    }

    private static byte[] pcm16Le(int... samples) {
        ByteBuffer buffer = ByteBuffer.allocate(samples.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int sample : samples) {
            buffer.putShort((short) sample);
        }
        return buffer.array();
    }
}
