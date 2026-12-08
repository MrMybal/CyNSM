# Copyright (c) 2026 CyNSM Contributors
# SPDX-License-Identifier: MIT

get_target_property(_cynsm_spv_dir cynsm_vk CYNSM_SPIRV_OUTPUT_DIR)

add_executable(cynsm-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_quality_train.cpp
)
target_link_libraries(cynsm-tests-vulkan
    PRIVATE
        cynsm::train
        cynsm::vk
        cynnl::vk_headless
        doctest::doctest
)
target_compile_definitions(cynsm-tests-vulkan
    PRIVATE
        CYNSM_SPIRV_DIR="${_cynsm_spv_dir}"
)
cynsm_configure_target(cynsm-tests-vulkan)
add_test(NAME cynsm-tests-vulkan COMMAND cynsm-tests-vulkan)
