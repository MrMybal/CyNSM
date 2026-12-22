// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Single-pass fused CyNSM Shadow Map evaluation using CyNNL 0.4.0 cynnlEvalInline().
// Compiled into 4 SPIR-V variants via preprocessor defines:
//   - default                         : CynnlInlineBuffers + FP16
//   - CYNSM_COOPVEC=1                 : CynnlInlineBuffers + CoopVec (auto FP16 fallback)
//   - CYNSM_INLINE_BDA=1              : CynnlInlineAddresses (BDA) + FP16
//   - CYNSM_INLINE_BDA=1 CYNSM_COOPVEC=1 : CynnlInlineAddresses (BDA) + CoopVec

import cynnl;
#if defined(CYNSM_COOPVEC)
import cynnl_inline_eval_coopvec;
#endif
import cynsm;

[[vk::binding(0, 0)]] StructuredBuffer<CynsmLightDesc> gLight;
[[vk::binding(1, 0)]] StructuredBuffer<CynsmFeatureNorm> gNorm;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;

#if defined(CYNSM_INLINE_BDA)
[[vk::binding(3, 0)]] StructuredBuffer<CynnlInlineAddresses> gNetAddrs;
[[vk::binding(4, 0)]] Texture2D<float4> gWorldPosDepth;
[[vk::binding(5, 0)]] Texture2D<float4> gWorldNormal;
[[vk::binding(6, 0)]] Texture2DArray<float4> gPyramid;
[[vk::binding(7, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gShadowOut;
#else
[[vk::binding(3, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(5, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(9, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(10, 0)]] ByteAddressBuffer gCoopBiases;
[[vk::binding(11, 0)]] Texture2D<float4> gWorldPosDepth;
[[vk::binding(12, 0)]] Texture2D<float4> gWorldNormal;
[[vk::binding(13, 0)]] Texture2DArray<float4> gPyramid;
[[vk::binding(14, 0)]] [vk::image_format("r32f")] RWTexture2D<float> gShadowOut;
#endif

struct PushConstants {
    uint width;
    uint height;
    uint smBaseW;
    uint smBaseH;
    uint outputMode;
    uint networkId;
};
[[vk::push_constant]] PushConstants pc;

#if defined(CYNSM_COOPVEC)
// Hidden width of the network, fixed at pipeline creation so that the driver keeps one evaluator and
// reserves no registers for the wider ones. 0 = read it from gEvalDesc (no specialization).
// VkNsmSession only runs this kernel for the widths evaluated below (kCoopVecWidths).
[vk::constant_id(0)] const uint kSpecHiddenWidth = 0u;

// Fast fixed-input (32 -> HidN -> ... -> 16) CoopVec evaluation built directly on CyNNL 0.4.0's
// cynnlCoopVecLayer + CynnlInlineEvalDesc + CynnlInlineBuffers / CynnlInlineAddresses.
// Avoids instantiating unused input/output combinations, shrinking SPIR-V by ~150x!
void cynsmEvalCoopVecWidth<int HidN, TLayers : ICynnlArray<CynnlCoopLayerMeta>, TBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TLayers gCoopLayers,
    TBytes gCoopWeights,
    TBytes gCoopBiases,
    float feat[32],
    out float outVis[4])
{
    bool opt = (desc.coopVecOptimalLayout != 0u);
    uint wStride = networkId * desc.coopVecWeightByteStride;
    uint rowMajorHalfOff = opt ? 0u : (wStride / 2u);
    uint optByteOff = opt ? wStride : 0u;
    uint biasHalfOff = networkId * desc.coopVecBiasHalfStride;
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    CoopVec<half, 32> x;
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) {
        x[i] = half(feat[i]);
    }
    CoopVec<half, HidN> h = cynnlCoopVecLayer<32, HidN>(
        x, gCoopLayers[0u], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(
            h, gCoopLayers[l], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
    }
    CoopVec<half, 16> y = cynnlCoopVecLayer<HidN, 16>(
        h, gCoopLayers[desc.numLayers - 1u], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
    outVis[0] = float(y[0]);
    outVis[1] = float(y[1]);
    outVis[2] = float(y[2]);
    outVis[3] = float(y[3]);
}

void cynsmEvalCoopVec<TLayers : ICynnlArray<CynnlCoopLayerMeta>, TBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TLayers gCoopLayers,
    TBytes gCoopWeights,
    TBytes gCoopBiases,
    float feat[32],
    out float outVis[4])
{
    uint width = (kSpecHiddenWidth != 0u) ? kSpecHiddenWidth : desc.hiddenWidth;
    if (width == 16u) {
        cynsmEvalCoopVecWidth<16>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, feat, outVis);
    } else if (width == 32u) {
        cynsmEvalCoopVecWidth<32>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, feat, outVis);
    } else if (width == 64u) {
        cynsmEvalCoopVecWidth<64>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, feat, outVis);
    } else {
        cynsmEvalCoopVecWidth<128>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, feat, outVis);
    }
}
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }

    float4 posDepth = gWorldPosDepth.Load(int3(int(tid.x), int(tid.y), 0));
    float linDepth = posDepth.w;
    if (!(linDepth > 0.0 && isfinite(linDepth))) {
        gShadowOut[tid.xy] = 1.0;
        return;
    }

    CynsmLightDesc light = gLight[0];
    float3 worldPos = posDepth.xyz;
    float3 worldNormal = cynsmSafeNormalize(gWorldNormal.Load(int3(int(tid.x), int(tid.y), 0)).xyz);
    float3 toLight = cynsmDirectionToLight(light, worldPos);
    float ndotl = dot(worldNormal, toLight);
    if (ndotl <= 0.0) {
        gShadowOut[tid.xy] = 0.0;
        return;
    }

    CynsmCascadeSelection sel = cynsmSelectCascade(light, linDepth);
    CynsmShadowProjection p0 = cynsmProjectToCascade(light, sel.primaryIndex, worldPos);
    if (!p0.inside) {
        gShadowOut[tid.xy] = 1.0;
        return;
    }

    float feat[32];
    cynsmExtractFeatures(p0, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, linDepth * cynsmMetersPerUnit(light), feat);

    if (sel.blendFactor > 1e-4 && sel.secondaryIndex != sel.primaryIndex) {
        CynsmShadowProjection p1 = cynsmProjectToCascade(light, sel.secondaryIndex, worldPos);
        if (p1.inside) {
            float feat1[32];
            cynsmExtractFeatures(p1, gPyramid, pc.smBaseW, pc.smBaseH, ndotl, linDepth * cynsmMetersPerUnit(light), feat1);
            float b = sel.blendFactor;
            for (uint k = 0u; k < 32u; ++k) {
                feat[k] = lerp(feat[k], feat1[k], b);
            }
        }
    }

    float adaptiveVis = feat[30];
    cynsmApplyNormalization(feat, gNorm[0]);

    CynnlInlineEvalDesc desc = gEvalDesc[0];
    float outVis[4] = {1.0, 0.0, 0.0, 0.0};

#if defined(CYNSM_COOPVEC)
#if defined(CYNSM_INLINE_BDA)
    CynnlInlineAddresses net = gNetAddrs[0];
    cynsmEvalCoopVec(desc, pc.networkId,
        CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers),
        CynnlBytesAt(net.coopWeights), CynnlBytesAt(net.coopBiases), feat, outVis);
#else
    cynsmEvalCoopVec(desc, pc.networkId, gCoopLayers, gCoopWeights, gCoopBiases, feat, outVis);
#endif
#else
    float inVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < 32u; ++i) {
        inVec[i] = feat[i];
    }
    for (uint i = 32u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }

    float outVec[CYNNL_MAX_HIDDEN];
#if defined(CYNSM_INLINE_BDA)
    CynnlInlineAddresses net = gNetAddrs[0];
    cynnlEvalInline(desc, pc.networkId, net, inVec, outVec);
#else
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
    cynnlEvalInline(desc, pc.networkId, net, inVec, outVec);
#endif
    outVis[0] = outVec[0];
    outVis[1] = outVec[1];
    outVis[2] = outVec[2];
    outVis[3] = outVec[3];
#endif

    float vis = 1.0;
    if (pc.outputMode == CYNSM_OUTPUT_HYBRID_FILTER) {
        vis = cynsmCombineHybrid(outVis[0], outVis[1], outVis[2], adaptiveVis);
    } else {
        vis = clamp(outVis[0], 0.0, 1.0);
    }
    gShadowOut[tid.xy] = isfinite(vis) ? vis : 1.0;
}
