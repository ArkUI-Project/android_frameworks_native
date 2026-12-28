/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <SkMatrix.h>
#include <SkRRect.h>
#include <SkRefCnt.h>
#include <SkShader.h>

namespace android::renderengine::skia {

class RuntimeEffectManager;

/**
 * Multiplies the shader with the coverage of rounded corners that have a continuous curvature, as
 * on iOS. Draw the result into a plain rect. The same curve as in hwui, utils/ContinuousCorner.
 *
 * Returns null where plain arcs have to be used: switched off (debug.arkui.continuous_corners),
 * corners too small to tell the difference, or shapes such as pills that have no room for it.
 */
sk_sp<SkShader> makeContinuousCornerShader(RuntimeEffectManager& effects, sk_sp<SkShader> child,
                                           const SkRRect& shape, const SkMatrix& matrix);

/** 1 if switched on, for shaders that draw corners themselves. */
float continuousCornersEnabled();

} // namespace android::renderengine::skia
