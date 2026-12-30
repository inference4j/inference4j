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
package io.github.inference4j.micronaut.graal;

import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

import org.graalvm.nativeimage.ImageSingletons;
import org.graalvm.nativeimage.Platform;
import org.graalvm.nativeimage.hosted.Feature.BeforeAnalysisAccess;
import org.graalvm.nativeimage.hosted.Feature.DuringAnalysisAccess;
import org.graalvm.nativeimage.hosted.Feature.DuringSetupAccess;
import org.graalvm.nativeimage.hosted.RuntimeClassInitialization;
import org.graalvm.nativeimage.hosted.RuntimeForeignAccess;
import org.graalvm.nativeimage.hosted.RuntimeJNIAccess;
import org.graalvm.nativeimage.hosted.RuntimeReflection;
import org.graalvm.nativeimage.hosted.RuntimeResourceAccess;

/**
 * Registers Linux AWT, Java2D, ImageIO, font, and HarfBuzz FFM metadata for GraalVM / Mandrel
 * Native Image builds when {@code BufferedImage} or {@code ImageIO} is reachable.
 *
 * <p>Uses reflection for JDK 25 {@code java.lang.foreign.*} APIs and {@link BeforeAnalysisAccess#findClassByName}
 * for internal {@code sun.*} types so this class compiles cleanly on Java 17.
 */
final class AwtNativeSupport {

    record FfmSignature(String returnType, List<String> argTypes) {
    }

    static final List<String> AWT_RUNTIME_INIT_PACKAGES = List.of(
            "com.sun.imageio",
            "java.awt",
            "javax.imageio",
            "sun.awt",
            "sun.datatransfer",
            "sun.font",
            "sun.java2d");

    static final List<String> AWT_REFLECT_CLASSES = List.of(
            "com.sun.imageio.plugins.common.I18N",
            "sun.awt.X11.XToolkit",
            "sun.awt.X11FontManager",
            "sun.awt.X11GraphicsEnvironment");

    static final List<String> AWT_REFLECT_CLASSES_WITH_METHODS = List.of(
            "javax.imageio.plugins.tiff.BaselineTIFFTagSet",
            "javax.imageio.plugins.tiff.ExifGPSTagSet",
            "javax.imageio.plugins.tiff.ExifInteroperabilityTagSet",
            "javax.imageio.plugins.tiff.ExifParentTIFFTagSet",
            "javax.imageio.plugins.tiff.ExifTIFFTagSet",
            "javax.imageio.plugins.tiff.FaxTIFFTagSet",
            "javax.imageio.plugins.tiff.GeoTIFFTagSet",
            "javax.imageio.plugins.tiff.TIFFTagSet",
            "sun.java2d.loops.OpaqueCopyAnyToArgb",
            "sun.java2d.loops.OpaqueCopyArgbToAny",
            "sun.java2d.loops.SetDrawLineANY",
            "sun.java2d.loops.SetDrawPathANY",
            "sun.java2d.loops.SetDrawPolygonsANY",
            "sun.java2d.loops.SetDrawRectANY",
            "sun.java2d.loops.SetFillPathANY",
            "sun.java2d.loops.SetFillRectANY",
            "sun.java2d.loops.SetFillSpansANY",
            "sun.font.HBShaper");

    static final List<String> DESKTOP_RESOURCES = List.of(
            "com/sun/imageio/plugins/common/iio-plugin.properties",
            "sun/java2d/cmm/profiles/CIEXYZ.pf",
            "sun/java2d/cmm/profiles/GRAY.pf",
            "sun/java2d/cmm/profiles/LINEAR_RGB.pf",
            "sun/java2d/cmm/profiles/PYCC.pf",
            "sun/java2d/cmm/profiles/sRGB.pf");

    static final List<String> LINUX_JAVA2D_JNI_CLASSES = List.of(
            "com.sun.imageio.plugins.jpeg.JPEGImageReader",
            "com.sun.imageio.plugins.jpeg.JPEGImageWriter",
            "java.awt.AlphaComposite",
            "java.awt.Color",
            "java.awt.Composite",
            "java.awt.GraphicsEnvironment",
            "java.awt.Rectangle",
            "java.awt.Transparency",
            "java.awt.color.CMMException",
            "java.awt.color.ColorSpace",
            "java.awt.color.ICC_ColorSpace",
            "java.awt.color.ICC_Profile",
            "java.awt.color.ICC_ProfileGray",
            "java.awt.color.ICC_ProfileRGB",
            "java.awt.geom.AffineTransform",
            "java.awt.geom.GeneralPath",
            "java.awt.geom.Path2D",
            "java.awt.geom.Path2D$Float",
            "java.awt.geom.Point2D$Float",
            "java.awt.geom.Rectangle2D$Float",
            "java.awt.image.AffineTransformOp",
            "java.awt.image.BandedSampleModel",
            "java.awt.image.BufferedImage",
            "java.awt.image.ColorModel",
            "java.awt.image.ComponentColorModel",
            "java.awt.image.ComponentSampleModel",
            "java.awt.image.ConvolveOp",
            "java.awt.image.DirectColorModel",
            "java.awt.image.IndexColorModel",
            "java.awt.image.Kernel",
            "java.awt.image.MultiPixelPackedSampleModel",
            "java.awt.image.PackedColorModel",
            "java.awt.image.PixelInterleavedSampleModel",
            "java.awt.image.Raster",
            "java.awt.image.SampleModel",
            "java.awt.image.SinglePixelPackedSampleModel",
            "javax.imageio.IIOException",
            "javax.imageio.plugins.jpeg.JPEGHuffmanTable",
            "javax.imageio.plugins.jpeg.JPEGQTable",
            "sun.awt.SunHints",
            "sun.awt.X11FontManager",
            "sun.awt.X11GraphicsConfig",
            "sun.awt.X11GraphicsDevice",
            "sun.awt.image.BufImgSurfaceData",
            "sun.awt.image.BufImgSurfaceData$ICMColorData",
            "sun.awt.image.ByteBandedRaster",
            "sun.awt.image.ByteComponentRaster",
            "sun.awt.image.ByteInterleavedRaster",
            "sun.awt.image.BytePackedRaster",
            "sun.awt.image.DataBufferNative",
            "sun.awt.image.GifImageDecoder",
            "sun.awt.image.ImageRepresentation",
            "sun.awt.image.ImagingLib",
            "sun.awt.image.IntegerComponentRaster",
            "sun.awt.image.IntegerInterleavedRaster",
            "sun.awt.image.ShortBandedRaster",
            "sun.awt.image.ShortComponentRaster",
            "sun.awt.image.ShortInterleavedRaster",
            "sun.awt.image.SunWritableRaster",
            "sun.awt.image.WritableRasterNative",
            "sun.font.CharToGlyphMapper",
            "sun.font.Font2D",
            "sun.font.FontConfigManager",
            "sun.font.FontConfigManager$FcCompFont",
            "sun.font.FontConfigManager$FontConfigFont",
            "sun.font.FontConfigManager$FontConfigInfo",
            "sun.font.FontManagerNativeLibrary",
            "sun.font.FontStrike",
            "sun.font.FontUtilities",
            "sun.font.FreetypeFontScaler",
            "sun.font.GlyphLayout",
            "sun.font.GlyphLayout$EngineRecord",
            "sun.font.GlyphLayout$GVData",
            "sun.font.GlyphLayout$LayoutEngine",
            "sun.font.GlyphLayout$LayoutEngineFactory",
            "sun.font.GlyphLayout$LayoutEngineKey",
            "sun.font.GlyphLayout$SDCache",
            "sun.font.GlyphLayout$SDCache$SDKey",
            "sun.font.GlyphList",
            "sun.font.PhysicalStrike",
            "sun.font.StrikeMetrics",
            "sun.font.TrueTypeFont",
            "sun.font.Type1Font",
            "sun.java2d.DefaultDisposerRecord",
            "sun.java2d.Disposer",
            "sun.java2d.InvalidPipeException",
            "sun.java2d.NullSurfaceData",
            "sun.java2d.SunGraphics2D",
            "sun.java2d.SunGraphicsEnvironment",
            "sun.java2d.SurfaceData",
            "sun.java2d.xr.XRSurfaceData",
            "sun.java2d.cmm.lcms.LCMS",
            "sun.java2d.cmm.lcms.LCMSImageLayout",
            "sun.java2d.cmm.lcms.LCMSProfile",
            "sun.java2d.cmm.lcms.LCMSTransform",
            "sun.java2d.loops.Blit",
            "sun.java2d.loops.BlitBg",
            "sun.java2d.loops.CompositeType",
            "sun.java2d.loops.DrawGlyphList",
            "sun.java2d.loops.DrawGlyphListAA",
            "sun.java2d.loops.DrawGlyphListLCD",
            "sun.java2d.loops.DrawLine",
            "sun.java2d.loops.DrawParallelogram",
            "sun.java2d.loops.DrawPath",
            "sun.java2d.loops.DrawPolygons",
            "sun.java2d.loops.DrawRect",
            "sun.java2d.loops.FillParallelogram",
            "sun.java2d.loops.FillPath",
            "sun.java2d.loops.FillRect",
            "sun.java2d.loops.FillSpans",
            "sun.java2d.loops.GraphicsPrimitive",
            "sun.java2d.loops.GraphicsPrimitiveMgr",
            "sun.java2d.loops.MaskBlit",
            "sun.java2d.loops.MaskFill",
            "sun.java2d.loops.ScaledBlit",
            "sun.java2d.loops.SurfaceType",
            "sun.java2d.loops.TransformHelper",
            "sun.java2d.loops.XORComposite",
            "sun.java2d.pipe.BufferedMaskBlit",
            "sun.java2d.pipe.GlyphListPipe",
            "sun.java2d.pipe.Region",
            "sun.java2d.pipe.RegionIterator",
            "sun.java2d.pipe.ShapeSpanIterator",
            "sun.java2d.pipe.SpanClipRenderer",
            "sun.java2d.pipe.SpanIterator",
            "sun.java2d.pipe.ValidatePipe");

    static final List<FfmSignature> HARFBUZZ_FFM_DOWNCALLS = List.of(
            new FfmSignature("ADDRESS", List.of("LONG")),
            new FfmSignature("ADDRESS", List.of("ADDRESS")),
            new FfmSignature("VOID", List.of("ADDRESS")),
            new FfmSignature("VOID", List.of(
                    "FLOAT", "ADDRESS", "ADDRESS", "ADDRESS",
                    "INT", "INT", "INT", "INT", "INT",
                    "FLOAT", "FLOAT",
                    "INT", "INT",
                    "ADDRESS", "ADDRESS")),
            new FfmSignature("ADDRESS", List.of("ADDRESS", "ADDRESS", "ADDRESS", "ADDRESS", "ADDRESS")));

    static final List<FfmSignature> HARFBUZZ_FFM_UPCALLS = List.of(
            new FfmSignature("INT", List.of("INT", "ADDRESS")),
            new FfmSignature("INT", List.of("ADDRESS", "ADDRESS", "INT", "INT", "ADDRESS", "ADDRESS")),
            new FfmSignature("INT", List.of("ADDRESS", "ADDRESS", "INT", "ADDRESS", "ADDRESS")),
            new FfmSignature("INT", List.of("ADDRESS", "ADDRESS", "INT", "ADDRESS")),
            new FfmSignature("INT", List.of("ADDRESS", "ADDRESS", "INT", "INT", "ADDRESS", "ADDRESS", "ADDRESS")),
            new FfmSignature("VOID", List.of(
                    "INT", "INT", "INT",
                    "FLOAT", "FLOAT", "FLOAT",
                    "INT", "INT",
                    "ADDRESS", "ADDRESS")));

    private AwtNativeSupport() {
    }

    static void registerDuringSetup(DuringSetupAccess access) {
        if (!Platform.includedIn(Platform.LINUX.class) || Runtime.version().feature() < 25) {
            return;
        }
        if (access.findClassByName("sun.font.HBShaper") == null) {
            return;
        }
        registerHarfBuzzFfm();
    }

    static void registerBeforeAnalysis(BeforeAnalysisAccess access) {
        RuntimeClassInitialization.initializeAtRunTime(AWT_RUNTIME_INIT_PACKAGES.toArray(String[]::new));
        if (!Platform.includedIn(Platform.LINUX.class)) {
            return;
        }

        Class<?> bufferedImageClass = access.findClassByName("java.awt.image.BufferedImage");
        Class<?> imageIoClass = access.findClassByName("javax.imageio.ImageIO");
        if (bufferedImageClass == null && imageIoClass == null) {
            return;
        }

        Class<?> desktopClass = bufferedImageClass != null ? bufferedImageClass : imageIoClass;
        AtomicBoolean registered = new AtomicBoolean(false);
        if (bufferedImageClass != null) {
            access.registerReachabilityHandler(a -> {
                if (registered.compareAndSet(false, true)) {
                    registerLinuxAwt(a, desktopClass);
                }
            }, bufferedImageClass);
        }
        if (imageIoClass != null) {
            access.registerReachabilityHandler(a -> {
                if (registered.compareAndSet(false, true)) {
                    registerLinuxAwt(a, desktopClass);
                }
            }, imageIoClass);
        }
    }

    private static void registerLinuxAwt(DuringAnalysisAccess access, Class<?> bufferedImageClass) {
        registerJniMethod(access, "java.lang.System", "load", String.class);
        registerJniMethod(access, "java.lang.System", "setProperty", String.class, String.class);

        registerJniMethod(access, "sun.awt.SunToolkit", "awtLock");
        registerJniMethod(access, "sun.awt.SunToolkit", "awtLockNotify");
        registerJniMethod(access, "sun.awt.SunToolkit", "awtLockNotifyAll");
        registerJniMethod(access, "sun.awt.SunToolkit", "awtLockWait", long.class);
        registerJniMethod(access, "sun.awt.SunToolkit", "awtUnlock");
        registerJniField(access, "sun.awt.SunToolkit", "AWT_LOCK");
        registerJniField(access, "sun.awt.SunToolkit", "AWT_LOCK_COND");

        registerJniMethod(access, "sun.awt.X11.XErrorHandlerUtil", "init", long.class);

        Class<?> xToolkit = access.findClassByName("sun.awt.X11.XToolkit");
        if (xToolkit != null) {
            RuntimeJNIAccess.register(xToolkit);
            RuntimeJNIAccess.register(xToolkit.getDeclaredFields());
        }

        for (String name : LINUX_JAVA2D_JNI_CLASSES) {
            Class<?> type = access.findClassByName(name);
            if (type == null) {
                continue;
            }
            RuntimeJNIAccess.register(type);
            RuntimeJNIAccess.register(type.getDeclaredConstructors());
            RuntimeJNIAccess.register(type.getDeclaredMethods());
            RuntimeJNIAccess.register(type.getDeclaredFields());
        }

        for (String name : AWT_REFLECT_CLASSES) {
            Class<?> type = access.findClassByName(name);
            if (type == null) {
                continue;
            }
            RuntimeReflection.register(type);
            RuntimeReflection.register(type.getDeclaredConstructors());
            RuntimeReflection.register(type.getDeclaredFields());
        }

        for (String name : AWT_REFLECT_CLASSES_WITH_METHODS) {
            Class<?> type = access.findClassByName(name);
            if (type == null) {
                continue;
            }
            RuntimeReflection.register(type);
            RuntimeReflection.register(type.getDeclaredConstructors());
            RuntimeReflection.register(type.getDeclaredMethods());
            RuntimeReflection.register(type.getDeclaredFields());
        }

        if (bufferedImageClass != null) {
            Module desktopModule = bufferedImageClass.getModule();
            if (desktopModule != null) {
                for (String resource : DESKTOP_RESOURCES) {
                    RuntimeResourceAccess.addResource(desktopModule, resource);
                }
            }
        }
    }

    private static void registerHarfBuzzFfm() {
        try {
            Class<?> supportClass = Class.forName("org.graalvm.nativeimage.impl.RuntimeForeignAccessSupport");
            if (!ImageSingletons.contains(supportClass)) {
                return;
            }
            Class<?> memoryLayoutClass = Class.forName("java.lang.foreign.MemoryLayout");
            Class<?> memoryLayoutArrayClass = Array.newInstance(memoryLayoutClass, 0).getClass();
            Class<?> valueLayoutClass = Class.forName("java.lang.foreign.ValueLayout");
            Class<?> functionDescriptorClass = Class.forName("java.lang.foreign.FunctionDescriptor");

            Method ofVoid = functionDescriptorClass.getMethod("ofVoid", memoryLayoutArrayClass);
            Method ofReturn = functionDescriptorClass.getMethod("of", memoryLayoutClass, memoryLayoutArrayClass);

            for (FfmSignature sig : HARFBUZZ_FFM_DOWNCALLS) {
                Object descriptor = createDescriptor(sig, memoryLayoutClass, valueLayoutClass, ofVoid, ofReturn);
                RuntimeForeignAccess.registerForDowncall(descriptor);
            }
            for (FfmSignature sig : HARFBUZZ_FFM_UPCALLS) {
                Object descriptor = createDescriptor(sig, memoryLayoutClass, valueLayoutClass, ofVoid, ofReturn);
                RuntimeForeignAccess.registerForUpcall(descriptor);
            }
        } catch (ReflectiveOperationException | UnsupportedOperationException ignored) {
            // Foreign Function & Memory API unavailable in this native-image runtime.
        }
    }

    static Object createDescriptor(
            FfmSignature signature,
            Class<?> memoryLayoutClass,
            Class<?> valueLayoutClass,
            Method ofVoid,
            Method ofReturn) throws ReflectiveOperationException {
        Object args = Array.newInstance(memoryLayoutClass, signature.argTypes().size());
        for (int i = 0; i < signature.argTypes().size(); i++) {
            Array.set(args, i, resolveLayout(valueLayoutClass, signature.argTypes().get(i)));
        }
        if ("VOID".equals(signature.returnType())) {
            return ofVoid.invoke(null, args);
        }
        Object returnLayout = resolveLayout(valueLayoutClass, signature.returnType());
        return ofReturn.invoke(null, returnLayout, args);
    }

    static Object resolveLayout(Class<?> valueLayoutClass, String type) throws ReflectiveOperationException {
        String fieldName = switch (type) {
            case "ADDRESS" -> "ADDRESS";
            case "INT" -> "JAVA_INT";
            case "LONG" -> "JAVA_LONG";
            case "FLOAT" -> "JAVA_FLOAT";
            default -> throw new IllegalArgumentException("Unsupported FFM layout token: " + type);
        };
        return valueLayoutClass.getField(fieldName).get(null);
    }

    private static void registerJniMethod(
            DuringAnalysisAccess access, String className, String methodName, Class<?>... parameterTypes) {
        Class<?> type = access.findClassByName(className);
        if (type == null) {
            return;
        }
        RuntimeJNIAccess.register(type);
        try {
            Method method = type.getDeclaredMethod(methodName, parameterTypes);
            RuntimeJNIAccess.register(method);
        } catch (NoSuchMethodException ignored) {
            // Method absent on this JDK version.
        }
    }

    private static void registerJniField(DuringAnalysisAccess access, String className, String fieldName) {
        Class<?> type = access.findClassByName(className);
        if (type == null) {
            return;
        }
        RuntimeJNIAccess.register(type);
        try {
            Field field = type.getDeclaredField(fieldName);
            RuntimeJNIAccess.register(field);
        } catch (NoSuchFieldException ignored) {
            // Field absent on this JDK version.
        }
    }
}
