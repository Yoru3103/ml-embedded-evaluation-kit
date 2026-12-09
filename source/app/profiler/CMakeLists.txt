#----------------------------------------------------------------------------
#  SPDX-FileCopyrightText: Copyright 2022, 2025 Arm Limited and/or its
#  affiliates <open-source-office@arm.com>
#  SPDX-License-Identifier: Apache-2.0
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#----------------------------------------------------------------------------

#######################################################
# Profiling library                                   #
#######################################################

project(profiler
        DESCRIPTION "Profiling API for applications."
        LANGUAGES C CXX)

add_library(profiler STATIC)

target_sources(profiler
        PRIVATE
        Profiler.cc)

target_include_directories(profiler PUBLIC include)

# Profiling API depends on the logging interface and the HAL library.
target_link_libraries(profiler PRIVATE hal mlek_log)

if (MLEK_INFERENCE_STAGE_PROFILING)
    if (NOT CPU_PROFILE_ENABLED OR NOT TARGET_PLATFORM MATCHES "^(mps3|mps4)$")
        message(FATAL_ERROR "MLEK_INFERENCE_STAGE_PROFILING requires Cortex-M cycle timing on MPS3 or MPS4 (CPU_PROFILE_ENABLED=ON)")
    endif()
    target_sources(profiler PRIVATE InferenceTiming.cc)
    target_compile_definitions(profiler PUBLIC MLEK_INFERENCE_STAGE_PROFILING
        PRIVATE MLEK_PROFILE_CPU_CLOCK=get_${TARGET_PLATFORM}_core_clock)
endif()

# Display status
message(STATUS "CMAKE_CURRENT_SOURCE_DIR: " ${CMAKE_CURRENT_SOURCE_DIR})
message(STATUS "*******************************************************")
message(STATUS "Library                                : " profiler)
message(STATUS "CMAKE_SYSTEM_PROCESSOR                 : " ${CMAKE_SYSTEM_PROCESSOR})
message(STATUS "*******************************************************")
