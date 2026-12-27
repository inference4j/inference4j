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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.SeekableByteChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Objects;

/**
 * Loads WAV audio files into {@link AudioData} for model inference.
 *
 * <p>Parses standard RIFF/WAVE PCM files (including {@code WAVE_FORMAT_EXTENSIBLE}
 * with the PCM sub-format GUID) in pure Java without {@code javax.sound.sampled}
 * or {@code java.desktop}. Supports 8-bit unsigned and 16-bit signed little-endian
 * PCM, mono or multi-channel, automatically converted to mono float32.
 */
public final class AudioLoader {

    private static final int RIFF_HEADER_SIZE = 12;
    private static final int CHUNK_HEADER_SIZE = 8;
    private static final int MIN_FMT_CHUNK_SIZE = 16;
    private static final int EXTENSIBLE_FMT_CHUNK_SIZE = 40;
    private static final int MIN_EXTENSIBLE_CB_SIZE = 22;
    private static final int WAVE_FORMAT_PCM = 1;
    private static final int WAVE_FORMAT_EXTENSIBLE = 0xFFFE;
    private static final int READ_BUFFER_TARGET_BYTES = 65536;

    // KSDATAFORMAT_SUBTYPE_PCM: {00000001-0000-0010-8000-00aa00389b71}
    private static final byte[] PCM_SUBFORMAT_GUID = {
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            (byte) 0x80, 0x00, 0x00, (byte) 0xAA, 0x00, 0x38, (byte) 0x9B, 0x71
    };

    private AudioLoader() {
    }

    /**
     * Loads a PCM WAV file and converts it to mono float32 samples.
     *
     * @param path path to the WAV file
     * @return audio data with mono float32 samples and the file's sample rate
     * @throws NullPointerException if {@code path} is null
     * @throws InferenceException   if the file cannot be read or has an invalid or unsupported format
     */
    public static AudioData load(Path path) {
        Objects.requireNonNull(path, "path");
        try (SeekableByteChannel channel = Files.newByteChannel(path, StandardOpenOption.READ)) {
            long fileSize = channel.size();
            if (fileSize < RIFF_HEADER_SIZE) {
                throw new InferenceException("Unsupported audio format (too short to be a RIFF/WAVE file): " + path);
            }

            ByteBuffer riffHeader = ByteBuffer.allocate(RIFF_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, riffHeader, path);
            byte[] riffBytes = riffHeader.array();
            String riffId = new String(riffBytes, 0, 4, StandardCharsets.US_ASCII);
            String waveId = new String(riffBytes, 8, 4, StandardCharsets.US_ASCII);
            if (!"RIFF".equals(riffId) || !"WAVE".equals(waveId)) {
                throw new InferenceException("Unsupported audio format (not a RIFF/WAVE file): " + path);
            }

            boolean hasFmt = false;
            boolean hasData = false;
            int channels = 0;
            int bitsPerSample = 0;
            long sampleRateLong = 0;
            long dataOffset = 0;
            long dataSize = 0;

            ByteBuffer chunkHeader = ByteBuffer.allocate(CHUNK_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
            long pos = RIFF_HEADER_SIZE;
            while (pos + CHUNK_HEADER_SIZE <= fileSize) {
                channel.position(pos);
                chunkHeader.clear();
                readFully(channel, chunkHeader, path);
                String chunkId = new String(chunkHeader.array(), 0, 4, StandardCharsets.US_ASCII);
                long chunkSize = Integer.toUnsignedLong(chunkHeader.getInt(4));
                long dataStart = pos + CHUNK_HEADER_SIZE;

                if (chunkSize > fileSize - dataStart) {
                    throw new InferenceException("Truncated WAV chunk '" + chunkId + "' in " + path);
                }

                if ("fmt ".equals(chunkId) && !hasFmt) {
                    if (chunkSize < MIN_FMT_CHUNK_SIZE) {
                        throw new InferenceException("Invalid WAV fmt chunk size (" + chunkSize + "): " + path);
                    }
                    int fmtBytesToRead = (int) Math.min(chunkSize, EXTENSIBLE_FMT_CHUNK_SIZE);
                    ByteBuffer fmtBuf = ByteBuffer.allocate(fmtBytesToRead).order(ByteOrder.LITTLE_ENDIAN);
                    readFully(channel, fmtBuf, path);

                    int audioFormat = Short.toUnsignedInt(fmtBuf.getShort(0));
                    channels = Short.toUnsignedInt(fmtBuf.getShort(2));
                    sampleRateLong = Integer.toUnsignedLong(fmtBuf.getInt(4));
                    int blockAlign = Short.toUnsignedInt(fmtBuf.getShort(12));
                    bitsPerSample = Short.toUnsignedInt(fmtBuf.getShort(14));

                    if (!isPcmFormat(audioFormat, chunkSize, fmtBuf)) {
                        throw new InferenceException(
                                "Unsupported audio format (expected PCM, got 0x"
                                        + Integer.toHexString(audioFormat) + "): " + path);
                    }
                    if (channels < 1) {
                        throw new InferenceException("Invalid WAV channel count (" + channels + "): " + path);
                    }
                    if (sampleRateLong < 1 || sampleRateLong > Integer.MAX_VALUE) {
                        throw new InferenceException("Invalid WAV sample rate (" + sampleRateLong + "): " + path);
                    }
                    if (bitsPerSample != 8 && bitsPerSample != 16) {
                        throw new InferenceException("Unsupported sample size: " + bitsPerSample + " bits");
                    }
                    int expectedBlockAlign = channels * (bitsPerSample / 8);
                    if (blockAlign != expectedBlockAlign) {
                        throw new InferenceException(
                                "Invalid WAV block align (" + blockAlign + ", expected "
                                        + expectedBlockAlign + "): " + path);
                    }
                    hasFmt = true;
                } else if ("data".equals(chunkId) && !hasData) {
                    dataOffset = dataStart;
                    dataSize = chunkSize;
                    hasData = true;
                }

                long chunkEnd = dataStart + chunkSize;
                if ((hasFmt && hasData) || chunkEnd >= fileSize) {
                    break;
                }
                // RIFF chunks are padded to an even byte boundary
                pos = chunkEnd + (chunkSize & 1L);
            }

            if (!hasFmt) {
                throw new InferenceException("Invalid WAV file (missing fmt chunk): " + path);
            }
            if (!hasData) {
                throw new InferenceException("Invalid WAV file (missing data chunk): " + path);
            }

            int bytesPerSample = bitsPerSample / 8;
            int frameSize = bytesPerSample * channels;
            long numFramesLong = dataSize / frameSize;
            if (numFramesLong > Integer.MAX_VALUE) {
                throw new InferenceException("WAV file too large: " + path);
            }

            int numFrames = (int) numFramesLong;
            float[] samples = new float[numFrames];
            if (numFrames > 0) {
                channel.position(dataOffset);
                int bufferSize = Math.max(frameSize, (READ_BUFFER_TARGET_BYTES / frameSize) * frameSize);
                byte[] buf = new byte[bufferSize];
                ByteBuffer readBuf = ByteBuffer.wrap(buf);
                long remainingBytes = (long) numFrames * frameSize;
                int frameIndex = 0;

                while (remainingBytes > 0) {
                    int toRead = (int) Math.min(buf.length, remainingBytes);
                    readBuf.clear().limit(toRead);
                    readFully(channel, readBuf, path);
                    int framesInChunk = toRead / frameSize;
                    for (int i = 0; i < framesInChunk; i++) {
                        float sum = 0f;
                        int frameOffset = i * frameSize;
                        for (int ch = 0; ch < channels; ch++) {
                            sum += decodeSample(buf, frameOffset + ch * bytesPerSample, bitsPerSample, false);
                        }
                        samples[frameIndex++] = sum / channels;
                    }
                    remainingBytes -= toRead;
                }
            }

            return new AudioData(samples, (int) sampleRateLong);
        } catch (IOException e) {
            throw new InferenceException("Failed to read audio file: " + path, e);
        }
    }

    private static boolean isPcmFormat(int audioFormat, long chunkSize, ByteBuffer fmtBuf) {
        if (audioFormat == WAVE_FORMAT_PCM) {
            return true;
        }
        if (audioFormat == WAVE_FORMAT_EXTENSIBLE && chunkSize >= EXTENSIBLE_FMT_CHUNK_SIZE) {
            int cbSize = Short.toUnsignedInt(fmtBuf.getShort(16));
            if (cbSize >= MIN_EXTENSIBLE_CB_SIZE && cbSize <= chunkSize - 18) {
                for (int i = 0; i < PCM_SUBFORMAT_GUID.length; i++) {
                    if (fmtBuf.get(24 + i) != PCM_SUBFORMAT_GUID[i]) {
                        return false;
                    }
                }
                return true;
            }
        }
        return false;
    }

    private static void readFully(SeekableByteChannel channel, ByteBuffer dst, Path path) throws IOException {
        while (dst.hasRemaining()) {
            if (channel.read(dst) < 0) {
                throw new InferenceException("Unexpected end of WAV file: " + path);
            }
        }
    }

    /**
     * Converts raw PCM bytes to mono float32 samples in {@code [-1.0, 1.0]}.
     *
     * <p>Handles 8-bit unsigned and 16-bit signed PCM, mono and multi-channel,
     * big and little endian.
     */
    static float[] toMonoFloat32(byte[] raw, int channels, int sampleSizeInBits, boolean bigEndian) {
        if (channels < 1) {
            throw new InferenceException("Invalid channel count: " + channels);
        }
        if (sampleSizeInBits != 8 && sampleSizeInBits != 16) {
            throw new InferenceException("Unsupported sample size: " + sampleSizeInBits + " bits");
        }
        int bytesPerSample = sampleSizeInBits / 8;
        int frameSize = Math.multiplyExact(bytesPerSample, channels);
        int numFrames = raw.length / frameSize;

        float[] mono = new float[numFrames];

        for (int i = 0; i < numFrames; i++) {
            float sum = 0f;
            for (int ch = 0; ch < channels; ch++) {
                int offset = i * frameSize + ch * bytesPerSample;
                sum += decodeSample(raw, offset, sampleSizeInBits, bigEndian);
            }
            mono[i] = sum / channels;
        }

        return mono;
    }

    private static float decodeSample(byte[] raw, int offset, int bits, boolean bigEndian) {
        if (bits == 8) {
            // 8-bit PCM is unsigned: 0-255, center at 128
            int unsigned = raw[offset] & 0xFF;
            return (unsigned - 128) / 128f;
        } else if (bits == 16) {
            int lo, hi;
            if (bigEndian) {
                hi = raw[offset];
                lo = raw[offset + 1] & 0xFF;
            } else {
                lo = raw[offset] & 0xFF;
                hi = raw[offset + 1];
            }
            short sample = (short) ((hi << 8) | lo);
            return sample / 32768f;
        } else {
            throw new InferenceException("Unsupported sample size: " + bits + " bits");
        }
    }
}
