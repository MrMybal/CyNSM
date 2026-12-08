# Copyright (c) 2026 CyNSM Contributors
# SPDX-License-Identifier: MIT
#
# Imports CyNNL >= 0.4.0 (cynnl::core, cynnl::vk, cynnl_add_slang_shader()).
#
#   - Default: add_subdirectory(${CYNNL_DIR}) (sibling checkout ../CyNNL).
#   - CYNSM_USE_INSTALLED_CYNNL=ON: find_package(CyNNL 0.4 CONFIG REQUIRED).

option(CYNSM_USE_INSTALLED_CYNNL
    "Use an installed CyNNL 0.4 package (find_package) instead of add_subdirectory" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH
    "Path to the CyNNL 0.4.0 source tree (add_subdirectory mode)")

if(CYNSM_USE_INSTALLED_CYNNL)
    find_package(CyNNL 0.4 CONFIG REQUIRED)
    message(STATUS "CyNSM: using installed CyNNL ${CyNNL_VERSION}")
else()
    get_filename_component(CYNNL_DIR_ABS "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${CYNNL_DIR_ABS}/CMakeLists.txt")
        message(FATAL_ERROR
            "CyNSM: CyNNL 0.4.0 not found at '${CYNNL_DIR_ABS}'. "
            "Pass -DCYNNL_DIR=/path/to/CyNNL or -DCYNSM_USE_INSTALLED_CYNNL=ON.")
    endif()

    file(STRINGS "${CYNNL_DIR_ABS}/CMakeLists.txt" _cynnl_version_line
         REGEX "^[ \t]*VERSION[ \t]+[0-9]+\\.[0-9]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _cynnl_version "${_cynnl_version_line}")
    if(_cynnl_version VERSION_LESS 0.4.0)
        message(FATAL_ERROR
            "CyNSM: CyNNL >= 0.4.0 is required (found '${_cynnl_version}' in ${CYNNL_DIR_ABS}).")
    endif()
    message(STATUS "CyNSM: using CyNNL ${_cynnl_version} from ${CYNNL_DIR_ABS}")

    set(CYNNL_ENABLE_VULKAN ${CYNSM_ENABLE_VULKAN} CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CYNNL_DIR_ABS}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
endif()

if(CYNSM_ENABLE_VULKAN AND NOT TARGET cynnl::vk)
    message(FATAL_ERROR
        "CyNSM: CYNSM_ENABLE_VULKAN=ON but CyNNL has no cynnl::vk target "
        "(CyNNL was built with CYNNL_ENABLE_VULKAN=OFF).")
endif()

# Provide doctest::doctest for CyNSM tests (MIT, header-only, reused from CyNNL third_party if needed)
if(CYNSM_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNSM_DOCTEST_DIR "" CACHE PATH "Directory containing doctest.h")
    set(_doctest_candidates
        "${CYNSM_DOCTEST_DIR}"
        "${CYNNL_DIR_ABS}/third_party/doctest"
        "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL/third_party/doctest"
    )
    set(_doctest_found "")
    foreach(_cand IN LISTS _doctest_candidates)
        if(_cand AND EXISTS "${_cand}/doctest.h")
            set(_doctest_found "${_cand}")
            break()
        endif()
    endforeach()
    if(NOT _doctest_found)
        find_package(doctest CONFIG QUIET)
    endif()
    if(NOT TARGET doctest::doctest)
        if(NOT _doctest_found)
            message(FATAL_ERROR
                "CyNSM: doctest.h not found. Pass -DCYNSM_DOCTEST_DIR=<dir> or use sibling ../CyNNL.")
        endif()
        add_library(cynsm_doctest INTERFACE)
        cmake_path(GET _doctest_found FILENAME _leaf)
        if(_leaf STREQUAL "doctest")
            cmake_path(GET _doctest_found PARENT_PATH _inc)
        else()
            set(_inc "${PROJECT_BINARY_DIR}/cynsm_doctest_include")
            file(MAKE_DIRECTORY "${_inc}/doctest")
            file(CONFIGURE OUTPUT "${_inc}/doctest/doctest.h"
                CONTENT "#include \"${_doctest_found}/doctest.h\"\n")
        endif()
        target_include_directories(cynsm_doctest SYSTEM INTERFACE "${_inc}")
        add_library(doctest::doctest ALIAS cynsm_doctest)
    endif()
endif()
