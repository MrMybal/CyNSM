cmake_minimum_required(VERSION 3.23)

project(CyNSM
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Shadow Map - Real-time neural shadow map reconstruction and filtering library built on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNSM_ENABLE_VULKAN      "Build Vulkan 1.3/1.4 + Slang runtime (cynsm_vk)"          ON)
option(CYNSM_EMBED_SPIRV        "Embed compiled SPIR-V shaders into cynsm_vk"               ON)
option(CYNSM_BUILD_TRAINER_CLI  "Build cynsm-train CLI executable"                          ${PROJECT_IS_TOP_LEVEL})
option(CYNSM_BUILD_TESTS        "Build unit, gradient, parity, and quality tests"           ${PROJECT_IS_TOP_LEVEL})
option(CYNSM_BUILD_BENCHMARKS   "Build Vulkan benchmarks (requires Vulkan)"                 ${PROJECT_IS_TOP_LEVEL})
option(CYNSM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (/WX, -Werror)"          OFF)
option(CYNSM_INSTALL            "Generate install rules and CyNSM CMake package (requires CYNSM_USE_INSTALLED_CYNNL=ON)" OFF)

set(CYNSM_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNSM public Slang module (import cynsm;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# Include by path so CyNNL's own CMAKE_MODULE_PATH lookups are never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags helper (PRIVATE so nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynsm_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNSM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNSM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated version header
# ---------------------------------------------------------------------------
set(CYNSM_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynsm/version.hpp.in "${CYNSM_GENERATED_INCLUDE_DIR}/cynsm/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynsm_core (ALIAS cynsm::core) - 100% C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynsm_core STATIC
    src/core/config.cpp
    src/core/projection.cpp
    src/core/pyramid.cpp
    src/core/features.cpp
    src/core/analytical.cpp
    src/core/loss.cpp
    src/core/format.cpp
    src/core/cpu_session.cpp
    src/core/test_scene.cpp
)
add_library(cynsm::core ALIAS cynsm_core)

target_include_directories(cynsm_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSM_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsm_core PUBLIC cxx_std_20)
target_link_libraries(cynsm_core PUBLIC cynnl::core)
set_target_properties(cynsm_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynsm_configure_target(cynsm_core)

# ---------------------------------------------------------------------------
# Target: cynsm_vk (ALIAS cynsm::vk) - Vulkan 1.3/1.4 + Slang (optional)
# ---------------------------------------------------------------------------
if(CYNSM_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynsm_train (ALIAS cynsm::train) + CLI cynsm-train
# ---------------------------------------------------------------------------
add_library(cynsm_train STATIC
    src/train/trainer.cpp
)
add_library(cynsm::train ALIAS cynsm_train)

target_include_directories(cynsm_train
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSM_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsm_train PUBLIC cxx_std_20)
target_link_libraries(cynsm_train PUBLIC cynsm::core)
if(CYNSM_ENABLE_VULKAN AND TARGET cynsm::vk)
    target_link_libraries(cynsm_train PUBLIC cynsm::vk)
    target_compile_definitions(cynsm_train PUBLIC CYNSM_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynsm_train PUBLIC cynnl::vk_headless)
        target_compile_definitions(cynsm_train PUBLIC CYNSM_HAS_VK_HEADLESS=1)
    endif()
else()
    target_compile_definitions(cynsm_train PUBLIC CYNSM_HAS_VULKAN=0 CYNSM_HAS_VK_HEADLESS=0)
endif()
set_target_properties(cynsm_train PROPERTIES EXPORT_NAME train DEBUG_POSTFIX d)
cynsm_configure_target(cynsm_train)

if(CYNSM_BUILD_TRAINER_CLI)
    add_executable(cynsm-train src/train/main_cli.cpp)
    target_link_libraries(cynsm-train PRIVATE cynsm::train)
    cynsm_configure_target(cynsm-train)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNSM_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNSM_HAS_VK_HEADLESS TRUE)
endif()

if(CYNSM_BUILD_TESTS)
    enable_testing()

    add_executable(cynsm-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_format_crc.cpp
        tests/cpu/test_projection_csm.cpp
        tests/cpu/test_light_space.cpp
        tests/cpu/test_loss_grad.cpp
        tests/cpu/test_scene_and_train.cpp
    )
    target_link_libraries(cynsm-tests-cpu PRIVATE cynsm::train doctest::doctest)
    cynsm_configure_target(cynsm-tests-cpu)
    add_test(NAME cynsm-tests-cpu COMMAND cynsm-tests-cpu)

    if(CYNSM_ENABLE_VULKAN AND TARGET cynsm::vk AND CYNSM_HAS_VK_HEADLESS
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNSM_BUILD_BENCHMARKS AND CYNSM_ENABLE_VULKAN AND TARGET cynsm::vk AND CYNSM_HAS_VK_HEADLESS
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export
# ---------------------------------------------------------------------------
if(CYNSM_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNSM_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNSM" CACHE STRING
        "Install directory of the CyNSM CMake package")
    set(CYNSM_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynsm/slang" CACHE STRING
        "Install directory of the public Slang module")

    set(_cynsm_install_targets cynsm_core cynsm_train)
    if(TARGET cynsm_vk)
        list(APPEND _cynsm_install_targets cynsm_vk)
    endif()

    install(TARGETS ${_cynsm_install_targets}
        EXPORT CyNSMTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY include/cynsm
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CYNSM_GENERATED_INCLUDE_DIR}/cynsm/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynsm"
    )
    install(DIRECTORY "${CYNSM_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNSM_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(EXPORT CyNSMTargets
        NAMESPACE cynsm::
        FILE CyNSMTargets.cmake
        DESTINATION "${CYNSM_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNSMConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNSMConfig.cmake"
        INSTALL_DESTINATION "${CYNSM_INSTALL_CMAKEDIR}"
        PATH_VARS CYNSM_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNSMConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNSMConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNSMConfigVersion.cmake"
        DESTINATION "${CYNSM_INSTALL_CMAKEDIR}"
    )
endif()
