// Copyright (c) 2026 CyNSM Contributors
// SPDX-License-Identifier: MIT
//
// Declarative list of all CyNSM Vulkan compute programs compiled by Slang.
// Every shader is compiled with:
//   -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
//
// CYNSM_PROGRAM(name, source, entry, profile, capabilities, defines)

CYNSM_PROGRAM(sm_pyramid_init, "sm_pyramid_init.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(sm_pyramid_down, "sm_pyramid_down.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_eval_inline_fp16, "nsm_eval_inline.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_eval_inline_coopvec, "nsm_eval_inline.slang", "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSM_COOPVEC=1")
CYNSM_PROGRAM(nsm_eval_inline_bda_fp16, "nsm_eval_inline.slang", "main", "spirv_1_6", "", "CYNSM_INLINE_BDA=1")
CYNSM_PROGRAM(nsm_eval_inline_bda_coopvec, "nsm_eval_inline.slang", "main", "spirv_1_6", "spvCooperativeVectorNV", "CYNSM_INLINE_BDA=1 CYNSM_COOPVEC=1")
CYNSM_PROGRAM(nsm_eval_inline_dp4a, "nsm_eval_inline_dp4a.slang", "main", "spirv_1_6", "sm_6_4", "")
CYNSM_PROGRAM(nsm_extract_features, "nsm_extract_features.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_finalize_batch, "nsm_finalize_batch.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_analytical, "nsm_analytical.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_temporal, "nsm_temporal.slang", "main", "spirv_1_6", "", "")
CYNSM_PROGRAM(nsm_loss_grad, "nsm_loss_grad.slang", "main", "spirv_1_6", "", "")
