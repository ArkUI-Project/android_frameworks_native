/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ContinuousCorner.h"

#include <SkM44.h>
#include <SkRuntimeEffect.h>
#include <SkString.h>
#include <android-base/properties.h>

#include <algorithm>
#include <cmath>

#include "RuntimeEffectManager.h"

namespace android::renderengine::skia {

const SkString kEffectSource_ContinuousCornerEffect(R"(
    uniform shader child;
    uniform float4 in_rect;
    uniform float4 in_radii;  // topLeft, topRight, bottomRight, bottomLeft
    uniform float in_scale;

    half4 main(float2 xy) {
        half4 color = child.eval(xy);
        float2 b = (in_rect.zw - in_rect.xy) * 0.5;
        float2 d = xy - in_rect.xy - b;
        float r = (d.y < 0.0) ? ((d.x < 0.0) ? in_radii.x : in_radii.y)
                              : ((d.x < 0.0) ? in_radii.w : in_radii.z);
        if (r <= 0.0) return color;
        float k = clamp((min(b.x, b.y) / r - 1.0) / 0.528665, 0.0, 1.0);
        float n = 2.0 + 0.56 * k;
        float reach = r * (1.0 + 0.22 * k);
        float2 u = 1.0 - (b - abs(d)) / reach;
        if (u.x <= 0.0 || u.y <= 0.0) return color;
        float f = pow(pow(u.x, n) + pow(u.y, n), 1.0 / n);
        float slope = length(pow(u / f, float2(n - 1.0)));
        return color * half(clamp((1.0 - f) * reach / slope * in_scale + 0.5, 0.0, 1.0));
    }
)");

float continuousCornersEnabled() {
    static const bool enabled = base::GetBoolProperty("debug.arkui.continuous_corners", false);
    return enabled ? 1.f : 0.f;
}

sk_sp<SkShader> makeContinuousCornerShader(RuntimeEffectManager& effects, sk_sp<SkShader> child,
                                           const SkRRect& shape, const SkMatrix& matrix) {
    constexpr float kMinRadius = 20.f;
    if (!child || continuousCornersEnabled() == 0.f || shape.isRect() || shape.isEmpty() ||
        matrix.hasPerspective()) {
        return nullptr;
    }
    SkV4 radii;
    float largest = 0.f;
    for (int i = 0; i < 4; i++) {
        const SkVector radius = shape.radii(static_cast<SkRRect::Corner>(i));
        if (std::abs(radius.fX - radius.fY) > 0.5f) return nullptr;
        radii[i] = radius.fX;
        largest = std::max(largest, radius.fX);
    }
    const float room = std::min(shape.width(), shape.height()) / 2;
    const float scale = matrix.mapRadius(1.f);
    if (largest * scale < kMinRadius || room < largest * 1.01f) return nullptr;

    SkRuntimeShaderBuilder builder(effects.getKnownRuntimeEffect(kContinuousCornerEffect));
    const SkRect& rect = shape.rect();
    builder.child("child") = std::move(child);
    builder.uniform("in_rect") = SkV4{rect.fLeft, rect.fTop, rect.fRight, rect.fBottom};
    builder.uniform("in_radii") = radii;
    builder.uniform("in_scale") = scale;
    return builder.makeShader();
}

} // namespace android::renderengine::skia
