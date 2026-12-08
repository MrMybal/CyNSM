# Copyright (c) 2026 CyNSM Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsm-bench
    main.cpp
)
target_link_libraries(cynsm-bench
    PRIVATE
        cynsm::train
        cynsm::vk
        cynnl::vk_headless
)
cynsm_configure_target(cynsm-bench)
