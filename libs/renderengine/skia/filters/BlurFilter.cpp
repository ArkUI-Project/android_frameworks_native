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
#include <SkImageFilters.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/trace.h>
#include <include/gpu/ganesh/SkImageGanesh.h>
#include <include/gpu/graphite/Image.h>
#include <log/log.h>
#include <src/core/SkBlurEngine.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

namespace {

bool isAdvancedMaterialEnabled() {
#if defined(__ANDROID__)
    static std::atomic<const prop_info*> sPropInfo{nullptr};
    static std::atomic<uint32_t> sSerial{0};
    static std::atomic<bool> sEnabled{true};

    const prop_info* pi = sPropInfo.load(std::memory_order_acquire);
    if (!pi) {
        pi = __system_property_find("persist.sys.arkui.advanced_material");
        if (!pi) {
            return true;
        }
        sPropInfo.store(pi, std::memory_order_release);
    }
    const uint32_t serial = __system_property_serial(pi);
    if (serial != sSerial.load(std::memory_order_acquire)) {
        char value[PROP_VALUE_MAX] = {};
        __system_property_read_callback(
                pi,
                [](void* cookie, const char*, const char* val, uint32_t) {
                    if (val) {
                        std::strncpy(static_cast<char*>(cookie), val, PROP_VALUE_MAX - 1);
                    }
                },
                value);
        const bool enabled = (value[0] == '\0' || value[0] != '0');
        sEnabled.store(enabled, std::memory_order_release);
        sSerial.store(serial, std::memory_order_release);
        return enabled;
    }
    return sEnabled.load(std::memory_order_acquire);
#else
    return false;
#endif
}

} // namespace

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// Variable-radius separable Gaussian, following miuix-blur's progressive shader.
// Copyright 2026, compose-miuix-ui contributors (Apache-2.0).
// Adapted for the compositor: full-resolution source, bounded sampling work and no CPU readback.
const SkString kEffectSource_BlurFilter_ProgressiveEffect(R"(
    uniform shader child;
    uniform float2 sampleStep;
    uniform float3 gradient;
    uniform float maxSigma;

    half4 main(float2 xy) {
        float raw = clamp(dot(gradient.xy, xy) + gradient.z, 0.0, 1.0);
        float sigma = maxSigma * min(3.0 * raw * raw * (3.0 - 2.0 * raw), 1.0);
        half4 color = child.eval(xy);
        if (sigma < 0.1) return color;

        // w(n) = q^(n*n). The ratio of successive weights changes by a factor of q^2
        // each step. Both weights and their bilinear position need just one exp per pixel.
        float ratio = exp(-0.5 / (sigma * sigma));
        float stepRatio = ratio * ratio;
        float even = 1.0;
        float total = 1.0;
        // Keep the full 24px support at sigma=8. Beyond six sigma the remaining
        // weights are below half precision's smallest representable positive value.
        for (int i = 0; i < 12; i++) {
            float d = 2.0 * float(i) + 1.0;
            if (d > 6.0 * sigma) break;
            float odd = even * ratio;
            ratio *= stepRatio;
            even = odd * ratio;
            float weight = odd + even;
            float2 offset = sampleStep * (d + ratio / (1.0 + ratio));
            ratio *= stepRatio;
            color += (child.eval(xy + offset) + child.eval(xy - offset)) * half(weight);
            total += 2.0 * weight;
        }
        return color / half(total);
    }
)");

// Like miuix-blur's progressive stack, blend Gaussian scales per pixel, with a
// variable-radius full-resolution endpoint instead of fading crisp edges over a blur.
const SkString kEffectSource_BlurFilter_ProgressiveCompositeEffect(R"(
    uniform shader sharp;
    uniform shader weak;
    uniform shader medium;
    uniform shader strong;
    uniform float3 gradient;

    half4 main(float2 xy) {
        float raw = clamp(dot(gradient.xy, xy) + gradient.z, 0.0, 1.0);
        float p = 3.0 * raw * raw * (3.0 - 2.0 * raw);
        if (p < 1.0) {
            half4 color = sharp.eval(xy);
            if (p <= 0.75) return color;
            return mix(color, weak.eval(xy), smoothstep(0.75, 1.0, p));
        }
        if (p < 2.0) return mix(weak.eval(xy), medium.eval(xy), smoothstep(1.0, 2.0, p));
        return mix(medium.eval(xy), strong.eval(xy), smoothstep(2.0, 3.0, p));
    }
)");

// Advanced optical glass material for rounded blur regions, adapted from miuix-glass,
// miuix-material (MaterialAgsl, GlassShader, GlassMaterials), and miuix-blur anti-banding dither.
// Copyright 2026, compose-miuix-ui contributors (Apache-2.0).
// Adapted for SurfaceFlinger RenderEngine: single-pass silhouette refraction, 3-tap AA rim
// lighting, neutral-protected vibrancy grading, and micro-noise anti-banding.
const SkString kEffectSource_BlurFilter_AdvancedGlassEffect(R"(
    uniform shader child;
    uniform shader sharpChild;
    uniform float2 in_origin;
    uniform float2 in_size;
    uniform float4 in_radii;   // topLeft, topRight, bottomRight, bottomLeft
    uniform float4 in_params;  // intensity, edgeWidth, thickness, ior

    const float3 kLumaWeights = float3(0.2126, 0.7152, 0.0722);
    const float kEdgeAmbient = 0.28;
    const float kRimBandFraction = 0.42;
    const float kMaxBevelSlope = 1.9;
    const float kEdgePow = 2.0;
    const float kNoiseCoeff = 0.0045;

    float luma(float3 c) {
        return dot(c, kLumaWeights);
    }

    float roundedBoxSdf(float2 p, float2 b, float r) {
        float2 d = p - b + r;
        return min(max(d.x, d.y), 0.0) + length(max(d, float2(0.0))) - r;
    }

    float pickRadius(float2 local, float2 b) {
        float top = (local.x < b.x) ? in_radii.x : in_radii.y;
        float bottom = (local.x < b.x) ? in_radii.w : in_radii.z;
        return min((local.y < b.y) ? top : bottom, min(b.x, b.y));
    }

    float silhouetteSdf(float2 local) {
        float2 b = in_size * 0.5;
        return roundedBoxSdf(abs(local - b), b, pickRadius(local, b));
    }

    float2 sdfGradient(float2 local) {
        float dx = silhouetteSdf(local + float2(0.5, 0.0)) - silhouetteSdf(local - float2(0.5, 0.0));
        float dy = silhouetteSdf(local + float2(0.0, 0.5)) - silhouetteSdf(local - float2(0.0, 0.5));
        float2 g = float2(dx, dy);
        float len = length(g);
        return (len < 0.0001) ? float2(0.0) : g / len;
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

    float softLightChannel(float d, float s) {
        float dd = (d <= 0.25) ? ((16.0 * d - 12.0) * d + 4.0) * d : sqrt(max(d, 0.0));
        return (s <= 0.5)
            ? d - (1.0 - 2.0 * s) * d * (1.0 - d)
            : d + (2.0 * s - 1.0) * (dd - d);
    }

    float3 gradeMaterial(float3 rgb, float intensity) {
        float l = luma(rgb);
        // Protect near-grey backdrops from acquiring false color cast while enriching real hues.
        float mean = (rgb.r + rgb.g + rgb.b) * 0.33333333;
        float chromaMask = smoothstep(0.02, 0.24, distance(rgb, float3(mean)));
        float sat = mix(1.0, 1.30, chromaMask * intensity);
        float3 graded = mix(float3(l), rgb, sat);

        // Adaptive light/dark glass tone response inspired by miuix GlassMaterials.
        float isBright = smoothstep(0.32, 0.68, l);
        float3 softTarget = mix(float3(0.16), float3(0.94), isBright);
        float3 soft = float3(
            softLightChannel(clamp(graded.r, 0.0, 1.0), softTarget.r),
            softLightChannel(clamp(graded.g, 0.0, 1.0), softTarget.g),
            softLightChannel(clamp(graded.b, 0.0, 1.0), softTarget.b));
        graded = mix(graded, soft, mix(0.26, 0.20, isBright) * intensity);

        // Subtle midtone lift on dark regions prevents crushed muddy glass.
        float shadowLift = (1.0 - smoothstep(0.0, 0.45, l)) * 0.045 * intensity;
        graded += float3(shadowLift);
        return clamp(graded, 0.0, 1.0);
    }

    float3 shadePixel(float2 xy, float2 local, float d, float2 gradient, float edge,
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

        color = gradeMaterial(color, intensity);

        if (rimZ > 0.001 && intensity > 0.001) {
            float rim = rimLighten(normal, color) * rimZ;
            color = liftToward(color, rim * 0.72 * intensity);
        }

        // Crisp outer Fresnel edge sheen matching miuix glass lip lighting.
        float fresnel = smoothstep(3.5, 0.0, -d) * intensity;
        if (fresnel > 0.001) {
            float dirLight = clamp(dot(normalize(gradient + float2(0.0001)), float2(-0.55, -0.83)), -1.0, 1.0);
            float lipBoost = mix(0.14, 0.34, dirLight * 0.5 + 0.5) * fresnel;
            color = liftToward(color, lipBoost);
        }

        // Subtle luminous bottom reflection, matching miuix GlassShader's inner bottom lift.
        float bottom = smoothstep(0.0, 1.0, local.y / max(in_size.y, 1.0));
        color += float3(bottom * bottom * 0.032 * intensity);
        return clamp(color, 0.0, 1.0);
    }

    float3 applyDither(float3 rgb, float2 xy, float intensity) {
        float3 p3 = fract(float3(xy.xyx) * float3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yxz + 33.33);
        float3 n = (fract((p3.xxy + p3.yzz) * p3.zyx) - 0.5) * (kNoiseCoeff * intensity);
        rgb.rg += n.x;
        rgb.rb += n.y;
        rgb.gb += n.z;
        return clamp(rgb, 0.0, 1.0);
    }

    half4 main(float2 xy) {
        float intensity = clamp(in_params.x, 0.0, 1.0);
        if (intensity <= 0.001) {
            return child.eval(xy).rgb1;
        }
        float2 local = xy - in_origin;
        float d = silhouetteSdf(local);
        float edge = max(in_params.y, 1.0);
        float thickness = in_params.z;
        float ior = in_params.w;

        float3 rgb;
        if (-d < edge) {
            float2 gradient = sdfGradient(local);
            if (length(gradient) > 0.5) {
                float2 gradStep = gradient * 0.375;
                rgb = shadePixel(xy - gradStep, local - gradStep, d - 0.375, gradient, edge, thickness, ior, intensity) * 0.25;
                rgb += shadePixel(xy, local, d, gradient, edge, thickness, ior, intensity) * 0.50;
                rgb += shadePixel(xy + gradStep, local + gradStep, d + 0.375, gradient, edge, thickness, ior, intensity) * 0.25;
            } else {
                rgb = shadePixel(xy, local, d, gradient, edge, thickness, ior, intensity);
            }
        } else {
            rgb = gradeMaterial(float3(child.eval(xy).rgb), intensity);
            float bottom = smoothstep(0.0, 1.0, local.y / max(in_size.y, 1.0));
            rgb = clamp(rgb + float3(bottom * bottom * 0.032 * intensity), 0.0, 1.0);
        }

        rgb = applyDither(rgb, xy, intensity);
        return half4(half3(rgb), half(1.0));
    }
)");

// Advanced backdrop grading and anti-banding dithering for full-screen rectangular blurs,
// adapted from miuix-blur and miuix-material (Apache-2.0).
// Copyright 2026, compose-miuix-ui contributors (Apache-2.0).
const SkString kEffectSource_BlurFilter_AdvancedBackdropEffect(R"(
    uniform shader child;
    uniform float in_intensity;
    uniform float2 in_origin;
    uniform float3 in_gradient;
    uniform float in_useGradient;

    const float3 kLumaWeights = float3(0.2126, 0.7152, 0.0722);
    const float kNoiseCoeff = 0.0045;

    float softLightChannel(float d, float s) {
        float dd = (d <= 0.25) ? ((16.0 * d - 12.0) * d + 4.0) * d : sqrt(max(d, 0.0));
        return (s <= 0.5)
            ? d - (1.0 - 2.0 * s) * d * (1.0 - d)
            : d + (2.0 * s - 1.0) * (dd - d);
    }

    half4 main(float2 xy) {
        half4 src = child.eval(xy);
        float eff = clamp(in_intensity, 0.0, 1.0);
        if (in_useGradient > 0.5) {
            float raw = clamp(dot(in_gradient.xy, xy + in_origin) + in_gradient.z, 0.0, 1.0);
            eff *= raw * raw * (3.0 - 2.0 * raw);
        }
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

        float3 p3 = fract(float3(xy.xyx) * float3(0.1031, 0.1030, 0.0973));
        p3 += dot(p3, p3.yxz + 33.33);
        float3 n = (fract((p3.xxy + p3.yzz) * p3.zyx) - 0.5) * (kNoiseCoeff * eff);
        rgb.rg += n.x;
        rgb.rb += n.y;
        rgb.gb += n.z;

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
        mProgressiveEffect(effectManager.mKnownEffects[kBlurFilter_ProgressiveEffect]),
        mProgressiveCompositeEffect(effectManager.mKnownEffects[kBlurFilter_ProgressiveCompositeEffect]),
        mAdvancedGlassEffect(effectManager.mKnownEffects[kBlurFilter_AdvancedGlassEffect]),
        mAdvancedBackdropEffect(effectManager.mKnownEffects[kBlurFilter_AdvancedBackdropEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

bool BlurFilter::isAdvancedMaterialActive() const {
    return isAdvancedMaterialEnabled();
}

// Keep Skia's prefiltered Gaussian at its native resolution until the composite.
// SkImages::MakeWithFilter lets both GPU backends reuse their filter textures.
static sk_sp<SkShader> makeProgressiveLevel(SkSurface* target, const sk_sp<SkImage>& input,
                                            float sigma, const SkIRect& work, SkIRect output) {
    const SkSamplingOptions linear(SkFilterMode::kLinear);
    auto filter = SkImageFilters::Blur(sigma, sigma, SkTileMode::kClamp, nullptr);
    SkIRect source = input->bounds();
    SkMatrix toDevice = SkMatrix::I();
    if (sigma > SkShaderBlurAlgorithm::kMaxLinearSigma) {
        // FilterResult::rescale centers its grid on the source subset, including the
        // kernel's reach. Changing that center shifts the samples on fine patterns.
        const int reach = SkBlurEngine::SigmaToRadius(sigma);
        if (!source.intersect(work.makeOutset(reach, reach))) return nullptr;
        const float scale = SkShaderBlurAlgorithm::kMaxLinearSigma / sigma;
        const auto center = SkRect::Make(source).center();
        const auto toLevel =
                SkMatrix::ScaleTranslate(scale, scale, -center.x() * scale, -center.y() * scale);
        // Cancel the filter's deferred upscale. Keep a one-texel border for bilerp.
        output = toLevel.mapRect(SkRect::Make(work)).roundOut().makeOutset(1, 1);
        if (!toLevel.invert(&toDevice)) return nullptr;
        filter = SkImageFilters::MatrixTransform(toLevel, linear, std::move(filter));
    }

    SkIRect subset;
    SkIPoint offset;
    const auto apply = [&](auto* backend) {
        return SkImages::MakeWithFilter(backend, input, filter.get(), source, output, &subset,
                                        &offset);
    };
    auto* recorder = target->recorder();
    auto image = recorder ? apply(recorder) : apply(target->recordingContext());
    if (!image) return nullptr;
    // A pooled texture may be larger than the valid result. Align and clamp to texel centers.
    toDevice.preTranslate(offset.x() - subset.left(), offset.y() - subset.top());
    auto shader = SkShaders::CoordClamp(image->makeShader(linear),
                                        SkRect::Make(subset).makeInset(0.5f, 0.5f));
    return shader ? shader->makeWithLocalMatrix(toDevice) : nullptr;
}

void BlurFilter::drawProgressiveBlur(SkSurface* target, SkCanvas* canvas,
                                     const SkRRect& effectRegion, uint32_t radius, float alpha,
                                     const sk_sp<SkImage>& input) {
    SFTRACE_CALL();
    if (!input || radius == 0 || alpha <= 0 || effectRegion.isEmpty()) return;

    const SkMatrix transform = canvas->getTotalMatrix();
    SkMatrix inverse;
    if (!transform.invert(&inverse)) return;
    const auto& bounds = effectRegion.rect();
    SkRect visible = transform.mapRect(bounds);
    if (!visible.intersect(SkRect::Make(canvas->getDeviceClipBounds())) ||
        !visible.intersect(SkRect::Make(input->bounds()))) {
        return;
    }

    // The shader uses p = 3 * smoothstep(0, 1, localY). Inverting it at the three
    // blend boundaries gives the only rows where each input can contribute.
    constexpr float kWeakStart = 0.32635182f;          // p = 0.75
    constexpr float kMediumStart = 0.38696314f;        // p = 1
    constexpr float kStrongStart = 1.f - kMediumStart; // p = 2
    auto band = [&](float start, float end) {
        if (transform.hasPerspective()) return visible.roundOut();
        SkRect local = bounds;
        local.fTop += start * bounds.height();
        local.fBottom = bounds.top() + end * bounds.height();
        SkRect rect = transform.mapRect(local);
        // Include the linear sampling footprint and rounding at the blend boundary.
        rect.outset(1.f, 1.f);
        return rect.intersect(visible) ? rect.roundOut() : SkIRect::MakeEmpty();
    };

    // All child shaders use device coordinates, even when their textures have
    // different origins. Clipping must never renormalize the gradient.
    const SkV3 gradient{inverse.getSkewY() / bounds.height(),
                        inverse.getScaleY() / bounds.height(),
                        (inverse.getTranslateY() - bounds.top()) / bounds.height()};
    const float sigma = std::min(radius, 256u) * 0.45f;
    const float weakSigma = std::min(sigma * 0.13f, 8.f);
    const SkSamplingOptions sampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    SkRuntimeShaderBuilder composite(mProgressiveCompositeEffect);
    composite.uniform("gradient") = gradient;

    SkIRect sharp = band(0.f, kMediumStart);
    if (!sharp.isEmpty()) {
        // Only the vertical pass reads this intermediate. The horizontal pass
        // samples the full backdrop directly, including pixels outside the clip.
        // Include the last bilinear pair used by the six-sigma cutoff in SkSL.
        sharp.outset(0, std::min(24, 2 * SkBlurEngine::SigmaToRadius(weakSigma)));
        if (!sharp.intersect(input->bounds())) return;
        auto surface =
                target->makeSurface(input->imageInfo().makeWH(sharp.width(), sharp.height()));
        if (!surface) return;
        SkRuntimeShaderBuilder builder(mProgressiveEffect);
        builder.uniform("gradient") = gradient;
        builder.uniform("maxSigma") = weakSigma;
        builder.uniform("sampleStep") = SkV2{1.f, 0.f};
        builder.child("child") = input->makeShader(sampling);
        const auto toSurface = SkMatrix::Translate(-sharp.left(), -sharp.top());
        SkPaint paint;
        paint.setBlendMode(SkBlendMode::kSrc);
        paint.setShader(builder.makeShader(&toSurface));
        surface->getCanvas()->drawPaint(paint);

        auto horizontal = surface->makeTemporaryImage();
        if (!horizontal) return;
        builder.child("child") =
                horizontal->makeShader(sampling, SkMatrix::Translate(sharp.left(), sharp.top()));
        builder.uniform("sampleStep") = SkV2{0.f, 1.f};
        composite.child("sharp") = builder.makeShader();
    }

    // Preserve the original three-sigma extent for downsampled levels. Full-resolution
    // levels need only their visible band since Skia adds the kernel reach itself.
    const int pad = SkBlurEngine::SigmaToRadius(sigma);
    SkIRect work = visible.roundOut().makeOutset(pad, pad);
    if (!work.intersect(input->bounds())) return;
    const struct {
        const char* name;
        float sigma;
        SkIRect rect;
    } levels[] = {{"weak", weakSigma, band(kWeakStart, kStrongStart)},
                  {"medium", sigma * 0.4f, band(kMediumStart, 1.f)},
                  {"strong", sigma, band(kStrongStart, 1.f)}};
    for (const auto& [name, levelSigma, output] : levels) {
        if (output.isEmpty()) continue;
        auto shader = makeProgressiveLevel(target, input, levelSigma, work, output);
        if (!shader) return;
        composite.child(name) = std::move(shader);
    }

    // Keep the leading edge free of opaque-backdrop color grading.
    SkPaint paint;
    paint.setShader(composite.makeShader(&inverse));
    paint.setDither(true);
    paint.setAlphaf(alpha);
    paint.setBlendMode(alpha == 1.f ? SkBlendMode::kSrc : SkBlendMode::kSrcOver);
    paint.setAntiAlias(!effectRegion.isRect());
    canvas->drawRRect(effectRegion, paint);
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha,
                                const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    sk_sp<SkShader> sharpShader;
    const bool needSharpShader = blurRadius < mMaxCrossFadeRadius ||
            (isAdvancedMaterialEnabled() && blurRadius > 0 && blurAlpha > 0.f &&
             !effectRegion.isRect() && mAdvancedGlassEffect && input != nullptr);
    if (needSharpShader) {
        LOG_ALWAYS_FATAL_IF(!input);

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

    if (isAdvancedMaterialEnabled() && blurRadius > 0 && blurAlpha > 0.f) {
        const float intensity = std::clamp(static_cast<float>(blurRadius) / 18.f, 0.f, 1.f);
        const SkRect& rect = effectRegion.rect();
        if (!effectRegion.isRect() && mAdvancedGlassEffect && rect.width() >= 12.f &&
            rect.height() >= 12.f) {
            const float tl = effectRegion.radii(SkRRect::kUpperLeft_Corner).fX;
            const float tr = effectRegion.radii(SkRRect::kUpperRight_Corner).fX;
            const float br = effectRegion.radii(SkRRect::kLowerRight_Corner).fX;
            const float bl = effectRegion.radii(SkRRect::kLowerLeft_Corner).fX;
            const float maxCorner = std::max({tl, tr, br, bl});
            const float minDim = std::min(rect.width(), rect.height());
            const float edgeWidth = std::clamp(
                    std::min(minDim * 0.24f, std::max(maxCorner * 0.95f, 18.f)), 14.f, 40.f);
            const float thickness = edgeWidth * 1.95f;

            SkRuntimeShaderBuilder glassBuilder(mAdvancedGlassEffect);
            glassBuilder.child("child") = baseShader;
            glassBuilder.child("sharpChild") = sharpShader ? sharpShader : baseShader;
            glassBuilder.uniform("in_origin") = SkV2{rect.left(), rect.top()};
            glassBuilder.uniform("in_size") = SkV2{rect.width(), rect.height()};
            glassBuilder.uniform("in_radii") = SkV4{tl, tr, br, bl};
            glassBuilder.uniform("in_params") = SkV4{intensity, edgeWidth, thickness, 1.52f};
            paint.setShader(glassBuilder.makeShader());
        } else if (mAdvancedBackdropEffect) {
            SkRuntimeShaderBuilder backdropBuilder(mAdvancedBackdropEffect);
            backdropBuilder.child("child") = baseShader;
            backdropBuilder.uniform("in_intensity") = intensity;
            backdropBuilder.uniform("in_origin") = SkV2{0.f, 0.f};
            backdropBuilder.uniform("in_gradient") = SkV3{0.f, 0.f, 0.f};
            backdropBuilder.uniform("in_useGradient") = 0.f;
            paint.setShader(backdropBuilder.makeShader());
        } else {
            paint.setShader(baseShader);
        }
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
