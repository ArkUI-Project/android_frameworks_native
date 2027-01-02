/*
 * Copyright 2021 The Android Open Source Project
 * Copyright 2026 The ArkUI Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>

#include <algorithm>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// Advanced optical glass material for rounded blur regions, adapted from miuix-glass,
// miuix-material (MaterialAgsl, GlassShader, GlassMaterials), and miuix-blur anti-banding dither.
// Copyright 2026, compose-miuix-ui contributors (Apache-2.0).
// Adapted for SurfaceFlinger RenderEngine: single-pass silhouette refraction, analytic rim
// lighting, neutral-protected vibrancy grading, and micro-noise anti-banding.
const SkString kEffectSource_BlurFilter_AdvancedGlassEffect(R"(
    uniform shader child;
    uniform shader sharpChild;
    uniform float2 in_origin;
    uniform float2 in_size;
    uniform float4 in_radii;   // topLeft, topRight, bottomRight, bottomLeft
    uniform float4 in_params;  // intensity, edgeWidth, thickness, ior

    const float kEdgeAmbient = 0.28;
    const float kRimBandFraction = 0.42;
    const float kMaxBevelSlope = 1.9;
    const float kEdgePow = 2.0;

    float luma(float3 c) {
        return dot(c, float3(0.2126, 0.7152, 0.0722));
    }

    float smooth5Map(float t) {
        t = clamp(mix(0.5, 1.0, t), 0.0, 1.0);
        t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        return (t - 0.5) * 2.0;
    }

    float edgeCurve(float x, float p) {
        if (x >= 0.85) return 1.0;
        float c = smooth5Map(sqrt(clamp(x, 0.0, 1.0)));
        return 1.0 - pow(max(1.0 - c, 0.0), p);
    }

    float edgeCurveSlope(float x, float p) {
        if (x >= 0.85) return 0.0;
        float t = sqrt(clamp(x, 0.000001, 1.0));
        float u = 0.5 + 0.5 * t;
        float um = u - 1.0;
        float c = smooth5Map(t);
        float slope = 15.0 * u * u * um * um / t;
        return min(p * pow(max(1.0 - c, 0.000001), p - 1.0) * slope, kMaxBevelSlope);
    }

    float3 liftToward(float3 color, float amount) {
        float v = luma(color);
        float w = smoothstep(0.0, 0.5, v);
        float k = mix(1.0 - v, v, w);
        float gain = 1.0 + smoothstep(0.0, 1.0, amount) * mix(0.75, 0.40, w);
        return (color + k) * gain - k;
    }

    float dynamicAdd(float3 color) {
        float toWhite = smoothstep(0.2, 1.0, distance(float3(1.0), color));
        return mix(0.8, mix(0.2, 1.0, toWhite), luma(color));
    }

    float lightFalloff(float3 normal, float3 direction, float intensity, float angleRange) {
        float dp = dot(normal, direction);
        float d = clamp(dp, -1.0, 1.0);
        float u = 1.0 - d;
        float positive = sqrt(u) * (u * (u * 0.04587603 + 0.10884186) + 1.41502593);
        float angle = (d < 0.0) ? (3.14159265 - positive) : positive;
        return max(dp, 0.0) * max(intensity * (1.0 - angle / max(angleRange, 0.0001)), 0.0);
    }

    float rimLighten(float3 normal, float3 color) {
        float3 lit = float3(normal.x, -normal.y, normal.z);
        float3 dir = normalize(float3(-0.45, 0.65, 0.55));
        float angleRange = 3.14159265 * 0.85;
        float primary = lightFalloff(lit, dir, 1.15, angleRange);
        float opposite = lightFalloff(lit, dir * float3(-1.0, -1.0, 1.0), 0.72, angleRange);
        float edgeFactor = clamp(length(lit.xy), 0.0, 1.0);
        float raw = clamp(primary + opposite + kEdgeAmbient * edgeFactor, 0.0, 1.0) * dynamicAdd(color);
        raw = pow(max(raw, 0.0001), 0.85);
        float knee = mix(1.0, 0.70, smoothstep(0.0, 0.5, luma(color)));
        return raw / (raw + knee);
    }

    float3 shadePixel(float2 xy, float d, float2 gradient, float edge,
                      float thickness, float ior, float intensity) {
        float depth = clamp(-d / edge, 0.0, 1.0);
        float shaped = edgeCurve(depth, kEdgePow);
        float nmlZ = edgeCurve(min(depth / kRimBandFraction, 1.0), 1.0);

        bool isFlat = shaped >= 1.0;
        float3 normal = isFlat
            ? float3(0.0, 0.0, 1.0)
            : normalize(float3(gradient * edgeCurveSlope(depth, kEdgePow), 1.0));

        float2 offset = float2(0.0);
        if (!isFlat && intensity > 0.001) {
            float3 bent = refract(float3(0.0, 0.0, -1.0), normal, 1.0 / max(ior, 1.0));
            offset = bent.xy * thickness * (1.0 - shaped) * intensity;
        }
        float3 color = float3(child.eval(xy + offset).rgb);

        // Optical bevel clarity: blend subtly dispersed crisp backdrop along the curved glass lip
        // so edges visibly bend underlying details while keeping the flat interior cleanly blurred.
        float bevelClarity = pow(clamp(1.0 - shaped, 0.0, 1.0), 1.65) * 0.62 * intensity;
        if (bevelClarity > 0.005) {
            float r = sharpChild.eval(xy + offset * 0.93).r;
            float g = sharpChild.eval(xy + offset).g;
            float b = sharpChild.eval(xy + offset * 1.07).b;
            color = mix(color, float3(r, g, b), bevelClarity);
        }

        float rimZ = 1.0 - nmlZ;
        if (rimZ > 0.001 && intensity > 0.001) {
            float3 bounced = reflect(float3(0.0, 0.0, -1.0), normal);
            float2 reflXy = xy + bounced.xy * (edge * 1.9 * (1.0 - shaped)) * intensity;
            float3 mirrored = float3(child.eval(reflXy).rgb);
            color = mix(color, mirrored, clamp(rimZ * 0.30 * intensity, 0.0, 0.42));
        }

        if (rimZ > 0.001 && intensity > 0.001) {
            float rim = rimLighten(normal, color) * rimZ;
            color = liftToward(color, rim * 0.72 * intensity);
        }

        // Crisp outer Fresnel edge sheen matching miuix glass lip lighting.
        float fresnel = (1.0 - smoothstep(0.0, 3.5, -d)) * intensity;
        if (fresnel > 0.001) {
            float dirLight = clamp(dot(normalize(gradient + float2(0.0001)), float2(-0.55, -0.83)), -1.0, 1.0);
            float lipBoost = mix(0.14, 0.34, dirLight * 0.5 + 0.5) * fresnel;
            color = liftToward(color, lipBoost);
        }

        return clamp(color, 0.0, 1.0);
    }

    half4 main(float2 xy) {
        float2 local = xy - in_origin;
        float2 halfSize = in_size * 0.5;
        float2 p = local - halfSize;
        float top = p.x < 0.0 ? in_radii.x : in_radii.y;
        float bottom = p.x < 0.0 ? in_radii.w : in_radii.z;
        float r = min(p.y < 0.0 ? top : bottom, min(halfSize.x, halfSize.y));
        float2 q = abs(p) - halfSize + r;
        float2 corner = max(q, float2(0.0));
        float len = length(corner);
        float d = min(max(q.x, q.y), 0.0) + len - r;
        if (-d >= in_params.y) {
            return child.eval(xy).rgb1;
        }
        // The derivative of the rounded box is the axis normal on straight sides and
        // the radial normal on corners. Skia already antialiases the outer silhouette.
        float2 axis = q.x > q.y ? float2(1.0, 0.0) : float2(0.0, 1.0);
        float2 gradient = sign(p) * (len > 0.0001 ? corner / len : axis);
        float3 rgb = shadePixel(xy, d, gradient, in_params.y, in_params.z,
                                in_params.w, in_params.x);
        return half4(half3(rgb), half(1.0));
    }
)");

// Shared color grading for the downsampled backdrop and rounded regions,
// adapted from miuix-blur and miuix-material (Apache-2.0).
// Copyright 2026, compose-miuix-ui contributors (Apache-2.0).
const SkString kEffectSource_BlurFilter_AdvancedBackdropEffect(R"(
    uniform shader child;
    uniform float in_intensity;

    const float3 kLumaWeights = float3(0.2126, 0.7152, 0.0722);

    float softLightChannel(float d, float s) {
        float dd = (d <= 0.25) ? ((16.0 * d - 12.0) * d + 4.0) * d : sqrt(max(d, 0.0));
        return (s <= 0.5)
            ? d - (1.0 - 2.0 * s) * d * (1.0 - d)
            : d + (2.0 * s - 1.0) * (dd - d);
    }

    half4 main(float2 xy) {
        half4 src = child.eval(xy);
        float eff = clamp(in_intensity, 0.0, 1.0);
        if (eff <= 0.001) return src;

        float3 rgb = float3(src.rgb);
        float l = dot(rgb, kLumaWeights);
        float mean = (rgb.r + rgb.g + rgb.b) * 0.33333333;
        float chromaMask = smoothstep(0.02, 0.24, distance(rgb, float3(mean)));
        float sat = mix(1.0, 1.28, chromaMask * eff);
        rgb = mix(float3(l), rgb, sat);

        float isBright = smoothstep(0.32, 0.68, l);
        float3 softTarget = mix(float3(0.16), float3(0.94), isBright);
        float3 soft = float3(
            softLightChannel(clamp(rgb.r, 0.0, 1.0), softTarget.r),
            softLightChannel(clamp(rgb.g, 0.0, 1.0), softTarget.g),
            softLightChannel(clamp(rgb.b, 0.0, 1.0), softTarget.b));
        rgb = mix(rgb, soft, mix(0.24, 0.20, isBright) * eff);
        rgb += float3((1.0 - smoothstep(0.0, 0.45, l)) * 0.030 * eff);

        return half4(half3(clamp(rgb, 0.0, 1.0)), src.a);
    }
)");

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mAdvancedGlassEffect(effectManager.mKnownEffects[kBlurFilter_AdvancedGlassEffect]),
        mAdvancedBackdropEffect(effectManager.mKnownEffects[kBlurFilter_AdvancedBackdropEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

sk_sp<SkImage> BlurFilter::gradeBackdrop(SkiaGpuContext* context, const sk_sp<SkImage>& blurred,
                                          uint32_t radius) const {
    // Grade once per blur radius before magnification (1/16 of the pixels). The same
    // image can then be sampled by both the shade and every card in it.
    auto target = context->createRenderTarget(blurred->imageInfo());
    if (!target) return blurred;

    SkRuntimeShaderBuilder builder(mAdvancedBackdropEffect);
    builder.child("child") = blurred->makeShader(SkSamplingOptions());
    builder.uniform("in_intensity") = std::min(radius / 18.f, 1.f);
    SkPaint paint;
    paint.setShader(builder.makeShader());
    paint.setBlendMode(SkBlendMode::kSrc);
    target->getCanvas()->drawPaint(paint);
    return target->makeTemporaryImage();
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input,
                                bool advancedMaterial) {
    SFTRACE_CALL();

    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    sk_sp<SkShader> sharpShader;
    const SkRect& rect = effectRegion.rect();
    const bool applyMaterial = advancedMaterial && blurRadius > 0 && blurAlpha > 0.f;
    const bool roundedGlass = applyMaterial && !effectRegion.isRect() && rect.width() >= 12.f &&
            rect.height() >= 12.f;
    if (blurRadius < mMaxCrossFadeRadius || roundedGlass) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case you might expect the matrix to simply be the canvas matrix.
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }
        sharpShader = input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                        inputMatrix);
    }

    sk_sp<SkShader> baseShader;
    if (blurRadius < mMaxCrossFadeRadius) {
        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;
        blurBuilder.child("originalInput") = sharpShader;

        blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

        baseShader = blurBuilder.makeShader();
    } else {
        baseShader = blurShader;
    }

    // Dither only on final output, after scaling the low resolution backdrop.
    paint.setDither(applyMaterial);
    if (roundedGlass) {
        const float intensity = std::min(blurRadius / 18.f, 1.f);
        const float tl = effectRegion.radii(SkRRect::kUpperLeft_Corner).fX;
        const float tr = effectRegion.radii(SkRRect::kUpperRight_Corner).fX;
        const float br = effectRegion.radii(SkRRect::kLowerRight_Corner).fX;
        const float bl = effectRegion.radii(SkRRect::kLowerLeft_Corner).fX;
        const float maxCorner = std::max({tl, tr, br, bl});
        const float minDim = std::min(rect.width(), rect.height());
        const float edgeWidth =
                std::clamp(std::min(minDim * 0.24f, std::max(maxCorner * 0.95f, 18.f)), 14.f,
                           40.f);
        const float thickness = edgeWidth * 1.95f;

        SkRuntimeShaderBuilder glassBuilder(mAdvancedGlassEffect);
        glassBuilder.child("child") = baseShader;
        glassBuilder.child("sharpChild") = sharpShader;
        glassBuilder.uniform("in_origin") = SkV2{rect.left(), rect.top()};
        glassBuilder.uniform("in_size") = SkV2{rect.width(), rect.height()};
        glassBuilder.uniform("in_radii") = SkV4{tl, tr, br, bl};
        glassBuilder.uniform("in_params") = SkV4{intensity, edgeWidth, thickness, 1.52f};
        paint.setShader(glassBuilder.makeShader());
    } else {
        paint.setShader(baseShader);
    }

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
