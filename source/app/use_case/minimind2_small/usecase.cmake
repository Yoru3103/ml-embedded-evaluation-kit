# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

set(${use_case}_ML_FRAMEWORK "${ML_FRAMEWORK_EXECUTORCH}")
if (NOT ${ML_FRAMEWORK} IN_LIST ${use_case}_ML_FRAMEWORK)
    set(${use_case}_supports_${ML_FRAMEWORK} OFF)
    return()
endif()

if (NOT TARGET_PLATFORM STREQUAL "mps4" OR
    NOT TARGET_SUBSYSTEM STREQUAL "sse-320" OR
    NOT ETHOS_U_NPU_ENABLED OR
    NOT ETHOS_U_NPU_ID STREQUAL "U85" OR
    NOT ETHOS_U_NPU_CONFIG_ID STREQUAL "Z1024" OR
    NOT ETHOS_U_NPU_MEMORY_MODE MATCHES "^(Dedicated_Sram|Shared_Sram)$")
    message(FATAL_ERROR
        "minimind2_small requires MPS4 SSE-320 U85 Z1024 Dedicated_Sram or Shared_Sram")
endif()

# The PTE was compiled for a 512 KiB dedicated SRAM cache.
if (ETHOS_U_NPU_MEMORY_MODE STREQUAL "Dedicated_Sram" AND ETHOS_U_NPU_CACHE_SIZE LESS 524288)
    message(FATAL_ERROR
        "minimind2_small requires ETHOS_U_NPU_CACHE_SIZE >= 524288 (512 KiB)")
endif()

USER_OPTION(${use_case}_NPU_CLOCK_HZ
    "Configured NPU clock for cycle-to-ms conversion."
    50000000 STRING)
if (NOT ${use_case}_NPU_CLOCK_HZ MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "MiniMind2 NPU clock must be a positive integer in Hz")
endif()
list(APPEND ${use_case}_COMPILE_DEFS
    "MINIMIND_NPU_CLOCK_HZ=${${use_case}_NPU_CLOCK_HZ}")
if (NOT FPGA_PLATFORM_SSE_320)
    list(APPEND ${use_case}_COMPILE_DEFS MINIMIND_FVP)
endif()
set(${use_case}_supports_${ML_FRAMEWORK} ON)

string(CONCAT DEFAULT_MODEL_PATH
    "${MLEK_ROOT}/resources_downloaded/minimind2_small/"
    "minimind2_small_u85_1024_ctx64_w8a16_embedding8_linear.pte")
USER_OPTION(${use_case}_MODEL_PATH
    "U85 Z1024 512 KiB dedicated SRAM MiniMind2 PTE."
    "${DEFAULT_MODEL_PATH}" FILEPATH)
USER_OPTION(${use_case}_ACTIVATION_BUF_SZ
    "ExecuTorch method pool in DDR."
    0x00180000 STRING)
USER_OPTION(${use_case}_SCRATCH_IN_SRAM
    "Place the ExecuTorch temporary scratch pool after the NPU cache in FPGA SRAM."
    OFF BOOL)
if (ETHOS_U_NPU_MEMORY_MODE STREQUAL "Shared_Sram" AND
    (NOT ${use_case}_SCRATCH_IN_SRAM OR NOT ETHOS_U_NPU_CACHE_SIZE EQUAL 0))
    message(FATAL_ERROR "MiniMind Shared_Sram requires SRAM scratch and zero dedicated cache")
endif()
USER_OPTION(${use_case}_METHOD_POOL_IN_SRAM
    "Place the ExecuTorch planned buffer, including persistent KV, in the second FPGA SRAM bank."
    OFF BOOL)
USER_OPTION(${use_case}_KV_ARENA
    "Place the independent persistent KV arena in DDR or SRAM."
    Combined STRING)
if (NOT ${use_case}_KV_ARENA MATCHES "^(Combined|DDR|SRAM)$")
    message(FATAL_ERROR "MiniMind KV arena must be Combined, DDR, or SRAM")
endif()
if (NOT ${use_case}_KV_ARENA STREQUAL "Combined")
    if (NOT FPGA_PLATFORM_SSE_320 OR NOT ${use_case}_SCRATCH_IN_SRAM OR
        ${use_case}_METHOD_POOL_IN_SRAM OR NOT ${use_case}_INT16_KV OR
        NOT ${use_case}_CONTEXT_LENGTH STREQUAL "128")
        message(FATAL_ERROR "Independent MiniMind KV requires the FPGA ctx128 INT16 SRAM scratch build")
    endif()
endif()
USER_OPTION(${use_case}_TOKENIZER_PATH
    "Exported MiniMind token byte table."
    "${MLEK_ROOT}/resources_downloaded/minimind2_small/tokenizer_bytes.bin" FILEPATH)
USER_OPTION(${use_case}_CACHE_RESET
    "Zero the persistent KV cache after load, before the first inference."
    ON BOOL)
if (NOT ${use_case}_CACHE_RESET)
    list(APPEND ${use_case}_COMPILE_DEFS MINIMIND_NO_CACHE_RESET)
endif()

if (NOT EXISTS "${${use_case}_MODEL_PATH}")
    message(FATAL_ERROR "MiniMind2 PTE not found: ${${use_case}_MODEL_PATH}")
endif()
if (NOT EXISTS "${${use_case}_TOKENIZER_PATH}")
    message(FATAL_ERROR "MiniMind tokenizer table not found: ${${use_case}_TOKENIZER_PATH}")
endif()

file(SIZE "${${use_case}_MODEL_PATH}" _minimind_pte_bytes)
file(SIZE "${${use_case}_TOKENIZER_PATH}" _minimind_tokenizer_bytes)
math(EXPR _minimind_method_pool_bytes "${${use_case}_ACTIVATION_BUF_SZ}")
math(EXPR _minimind_tmp_pool_bytes "${ML_FWK_TMP_MEM_SIZE}")
set(_minimind_method_ddr_bytes "${_minimind_method_pool_bytes}")
set(_minimind_tmp_ddr_bytes "${_minimind_tmp_pool_bytes}")
if (${use_case}_METHOD_POOL_IN_SRAM)
    set(_minimind_method_ddr_bytes 0)
endif()
if (${use_case}_KV_ARENA STREQUAL "DDR")
    math(EXPR _minimind_method_ddr_bytes "${_minimind_method_ddr_bytes} + 524288")
endif()
if (${use_case}_SCRATCH_IN_SRAM)
    set(_minimind_tmp_ddr_bytes 0)
endif()
math(EXPR _minimind_static_ddr_bytes
    "${_minimind_pte_bytes} + ${_minimind_method_ddr_bytes} + ${_minimind_tmp_ddr_bytes} + ${_minimind_tokenizer_bytes} + 15")
math(EXPR _minimind_ddr_budget_bytes "64 * 1024 * 1024")
if (_minimind_static_ddr_bytes GREATER _minimind_ddr_budget_bytes)
    message(FATAL_ERROR
        "MiniMind2 model and static pools exceed the 64 MiB DDR budget: "
        "${_minimind_static_ddr_bytes} bytes")
endif()

math(EXPR _minimind_ddr_base "0x70000000")
math(EXPR _minimind_ddr_end "0x74000000")
math(EXPR _minimind_pte_end "${_minimind_ddr_base} + ${_minimind_pte_bytes}")
math(EXPR _minimind_method_base "(${_minimind_pte_end} + 15) / 16 * 16")
math(EXPR _minimind_method_end
    "${_minimind_method_base} + ${_minimind_method_pool_bytes}")
if (${use_case}_METHOD_POOL_IN_SRAM)
    math(EXPR _minimind_assets_end
        "${_minimind_pte_end} + ${_minimind_tokenizer_bytes} + 15")
else()
    math(EXPR _minimind_assets_end
        "${_minimind_method_base} + ${_minimind_method_ddr_bytes} + ${_minimind_tokenizer_bytes} + 15")
endif()
math(EXPR _minimind_tmp_pool_base "${ML_FWK_TMP_MEM_BASE}")
math(EXPR _minimind_tmp_pool_end
    "${_minimind_tmp_pool_base} + ${_minimind_tmp_pool_bytes}")
math(EXPR _minimind_tmp_alignment "${_minimind_tmp_pool_base} % 16")
if (NOT _minimind_tmp_alignment EQUAL 0)
    message(FATAL_ERROR "MiniMind2 temporary pool base must be 16-byte aligned")
endif()

math(EXPR _minimind_sram_base "0x31000000")
math(EXPR _minimind_sram_size "0x00200000")
math(EXPR _minimind_sram_end "${_minimind_sram_base} + ${_minimind_sram_size}")
math(EXPR _minimind_sram1_base "0x31200000")
math(EXPR _minimind_sram1_size "0x00200000")
math(EXPR _minimind_sram1_end "${_minimind_sram1_base} + ${_minimind_sram1_size}")
if (${use_case}_METHOD_POOL_IN_SRAM)
    if (NOT ${use_case}_SCRATCH_IN_SRAM OR NOT FPGA_PLATFORM_SSE_320 OR
        _minimind_method_pool_bytes GREATER _minimind_sram1_size)
        message(FATAL_ERROR
            "SRAM method pool requires SRAM scratch, SSE-320 FPGA, and a method pool <= 2 MiB")
    endif()
endif()
if (${use_case}_SCRATCH_IN_SRAM)
    math(EXPR _minimind_expected_tmp_base
        "${_minimind_sram_base} + ${ETHOS_U_NPU_CACHE_SIZE}")
    math(EXPR _minimind_expected_tmp_size
        "${_minimind_sram_size} - ${ETHOS_U_NPU_CACHE_SIZE}")
    if (NOT FPGA_PLATFORM_SSE_320 OR
        NOT _minimind_tmp_pool_base EQUAL _minimind_expected_tmp_base OR
        NOT _minimind_tmp_pool_bytes EQUAL _minimind_expected_tmp_size)
        message(FATAL_ERROR
            "SRAM scratch must use the remainder of the first SRAM bank after the NPU cache")
    endif()
    if (_minimind_tmp_pool_base LESS _minimind_sram_base OR
        _minimind_tmp_pool_end GREATER _minimind_sram_end)
        message(FATAL_ERROR "MiniMind2 SRAM scratch pool exceeds the 2 MiB FPGA SRAM bank")
    endif()
else()
    if (NOT ${use_case}_METHOD_POOL_IN_SRAM AND
        _minimind_assets_end GREATER _minimind_tmp_pool_base)
        message(FATAL_ERROR
            "MiniMind2 method pool and tokenizer overlap the temporary pool: "
            "assets end by ${_minimind_assets_end}, temp starts at ${_minimind_tmp_pool_base}")
    endif()
    if (_minimind_tmp_pool_base LESS _minimind_ddr_base OR
        _minimind_tmp_pool_end GREATER _minimind_ddr_end)
        message(FATAL_ERROR
            "MiniMind2 temporary pool [${_minimind_tmp_pool_base}, "
            "${_minimind_tmp_pool_end}) must fit in DDR [${_minimind_ddr_base}, "
            "${_minimind_ddr_end})")
    endif()
endif()
if (_minimind_assets_end GREATER _minimind_ddr_end)
    message(FATAL_ERROR "MiniMind2 model, method pool, and tokenizer exceed DDR")
endif()
message(STATUS
    "MiniMind2 DDR layout: PTE [0x70000000, ${_minimind_pte_end}), "
    "tokenizer ends ${_minimind_assets_end}")
if (${use_case}_METHOD_POOL_IN_SRAM)
    math(EXPR _minimind_method_sram_end
        "${_minimind_sram1_base} + ${_minimind_method_pool_bytes}")
    message(STATUS
        "MiniMind2 ISRAM1 method pool [${_minimind_sram1_base}, "
        "${_minimind_method_sram_end})")
else()
    message(STATUS
        "MiniMind2 DDR method pool [${_minimind_method_base}, ${_minimind_method_end})")
endif()
if (${use_case}_SCRATCH_IN_SRAM)
    message(STATUS
        "MiniMind2 SRAM layout: NPU cache [0x31000000, ${_minimind_tmp_pool_base}), "
        "temporary scratch [${_minimind_tmp_pool_base}, ${_minimind_tmp_pool_end})")
else()
    message(STATUS
        "MiniMind2 temporary scratch [${_minimind_tmp_pool_base}, ${_minimind_tmp_pool_end}) in DDR")
endif()

# Dedicated_Sram normally routes region 1 (activations and scratch) through AXI EXT.
# MiniMind's SRAM variants place those buffers in system SRAM, so route region 1
# through the NPU's AXI SRAM interface for this use case.
if (${use_case}_SCRATCH_IN_SRAM OR ${use_case}_METHOD_POOL_IN_SRAM)
    if (NOT TARGET ethosu_core_driver)
        message(FATAL_ERROR "MiniMind SRAM placement requires the Ethos-U core driver target")
    endif()
    get_target_property(_minimind_ethosu_driver_defs
        ethosu_core_driver COMPILE_DEFINITIONS)
    if (NOT _minimind_ethosu_driver_defs)
        set(_minimind_ethosu_driver_defs)
    endif()
    list(FILTER _minimind_ethosu_driver_defs EXCLUDE REGEX "^NPU_REGIONCFG_1=")
    list(APPEND _minimind_ethosu_driver_defs "NPU_REGIONCFG_1=0")
    set_target_properties(ethosu_core_driver PROPERTIES
        COMPILE_DEFINITIONS "${_minimind_ethosu_driver_defs}")
    message(STATUS "MiniMind NPU region 1: AXI SRAM (SRAM scratch/activation buffers)")
endif()

# The model and method pool need the 64 MiB MPS4 DDR window.
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(_minimind_linker_suffix llvm)
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_minimind_linker_suffix gnu)
else()
    message(FATAL_ERROR "minimind2_small requires the GNU or LLVM MPS4 linker script")
endif()
string(CONCAT _minimind_default_linker
    "${MLEK_ROOT}/scripts/cmake/platforms/mps4/sse-320/"
    "mps4-sse-320.${_minimind_linker_suffix}.ld")
file(READ "${_minimind_default_linker}" _minimind_linker_script)
set(_minimind_linker_original "${_minimind_linker_script}")
string(REPLACE
    "DDR   (rwx) : ORIGIN = 0x70000000, LENGTH = 0x02000000"
    "DDR   (rwx) : ORIGIN = 0x70000000, LENGTH = 0x04000000"
    _minimind_linker_script "${_minimind_linker_script}")
if ("${_minimind_linker_script}" STREQUAL "${_minimind_linker_original}")
    message(FATAL_ERROR "Could not expand the MPS4 DDR region for MiniMind2")
endif()
if (${use_case}_SCRATCH_IN_SRAM)
    set(_minimind_tokenizer_ddr_limit "${_minimind_ddr_end}")
else()
    set(_minimind_tokenizer_ddr_limit "${ML_FWK_TMP_MEM_BASE}")
endif()
string(REPLACE "*(activation_buf_dram)"
    "*(activation_buf_dram)\n        . = ALIGN(16);\n        *(minimind_tokenizer)\n        ASSERT(. <= ${_minimind_tokenizer_ddr_limit}, \"MiniMind DDR assets exceed reserved DDR limit\");"
    _minimind_linker_script "${_minimind_linker_script}")
string(FIND "${_minimind_linker_script}" "*(minimind_tokenizer)"
    _minimind_tokenizer_section)
if (_minimind_tokenizer_section LESS 0)
    message(FATAL_ERROR "Could not add the MiniMind tokenizer linker section")
endif()
if (${use_case}_SCRATCH_IN_SRAM)
    string(CONCAT _minimind_sram_scratch_section
        "    .minimind_tmp_pool ${ML_FWK_TMP_MEM_BASE} (NOLOAD) :\n"
        "    {\n"
        "        __minimind_tmp_pool_start = .;\n"
        "        . = . + ${ML_FWK_TMP_MEM_SIZE};\n"
        "        __minimind_tmp_pool_end = .;\n"
        "    } > SRAM\n\n")
    if (${use_case}_METHOD_POOL_IN_SRAM OR ${use_case}_KV_ARENA STREQUAL "SRAM")
        string(APPEND _minimind_sram_scratch_section
            "    .minimind_method_pool ${_minimind_sram1_base} (NOLOAD) :\n"
            "    {\n"
            "        __minimind_method_pool_start = .;\n"
            "        KEEP(*(minimind_method_pool))\n"
            "        __minimind_method_pool_end = .;\n"
            "    } > SRAM\n\n")
    endif()
    if (_minimind_linker_suffix STREQUAL "llvm")
        set(_minimind_sram_insert_before "    .bss.at_bram (NOLOAD) :")
    else()
        set(_minimind_sram_insert_before "  .bss :")
    endif()
    string(REPLACE "${_minimind_sram_insert_before}"
        "${_minimind_sram_scratch_section}${_minimind_sram_insert_before}"
        _minimind_linker_script "${_minimind_linker_script}")
    string(FIND "${_minimind_linker_script}" ".minimind_tmp_pool"
        _minimind_sram_scratch_section_index)
    if (_minimind_sram_scratch_section_index LESS 0)
        message(FATAL_ERROR "Could not reserve the MiniMind2 SRAM scratch pool")
    endif()
    if (${use_case}_METHOD_POOL_IN_SRAM)
        string(FIND "${_minimind_linker_script}" ".minimind_method_pool"
            _minimind_method_pool_section_index)
        if (_minimind_method_pool_section_index LESS 0)
            message(FATAL_ERROR "Could not place the MiniMind2 method pool in ISRAM1")
        endif()
    endif()
endif()
set(_minimind_custom_linker
    "${CMAKE_BINARY_DIR}/mps4-sse-320-minimind2.${_minimind_linker_suffix}.ld")
file(WRITE "${_minimind_custom_linker}" "${_minimind_linker_script}")
set(${use_case}_LINKER_SCRIPT_OVERRIDE_PATH "${_minimind_custom_linker}")

# Validate the PTE with the same metadata checks as the other ExecuTorch use cases.
file(TO_CMAKE_PATH "${${use_case}_MODEL_PATH}" MINIMIND_MODEL_INC_PATH)
file(TO_CMAKE_PATH "${${use_case}_TOKENIZER_PATH}" MINIMIND_TOKENIZER_INC_PATH)
set(_minimind_pte_validation_script
    "${CMAKE_BINARY_DIR}/validate_minimind2_pte.py")
file(WRITE "${_minimind_pte_validation_script}"
    "from pathlib import Path\n"
    "from mlek_tools.validation.npu_validation import NpuValidationArgs\n"
    "from mlek_tools.validation.pte_validator import validate_pte_model\n"
    "validate_pte_model(Path(r'''${${use_case}_MODEL_PATH}'''), "
    "NpuValidationArgs(memory_mode='${ETHOS_U_NPU_MEMORY_MODE}', "
    "config='${ETHOS_U_NPU_CONFIG_ID}'))\n")
execute_process(
    COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${MLEK_GENERATOR_PYTHONPATH}"
        "${PYTHON}" "${_minimind_pte_validation_script}"
    RESULT_VARIABLE _minimind_validation_result)
if (NOT _minimind_validation_result EQUAL "0")
    message(FATAL_ERROR "MiniMind2 PTE validation failed")
endif()

configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/src/ModelData.cc.in"
    "${SRC_GEN_DIR}/MiniMindModelData.cc"
    @ONLY)
configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/src/TokenizerData.cc.in"
    "${SRC_GEN_DIR}/MiniMindTokenizerData.cc"
    @ONLY)

add_library(minimind2_options INTERFACE)
if (ETHOS_U_NPU_MEMORY_MODE STREQUAL "Shared_Sram")
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_SHARED_SRAM)
endif()
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/src/MiniMindCacheClamp.cc"
    PROPERTIES COMPILE_OPTIONS "-O2")
USER_OPTION(minimind2_small_CONTEXT_LENGTH
    "Static MiniMind2 PTE context length in tokens (64 or 128)."
    64 STRING)
if (NOT minimind2_small_CONTEXT_LENGTH MATCHES "^(64|128)$")
    message(FATAL_ERROR "MiniMind2 context length must be 64 or 128 tokens")
endif()
target_compile_definitions(minimind2_options INTERFACE
    "MINIMIND_CONTEXT_LENGTH=${minimind2_small_CONTEXT_LENGTH}")
if (minimind2_small_METHOD_POOL_IN_SRAM)
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_METHOD_POOL_IN_SRAM)
endif()
if (NOT minimind2_small_KV_ARENA STREQUAL "Combined")
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_SPLIT_KV)
    if (minimind2_small_KV_ARENA STREQUAL "SRAM")
        target_compile_definitions(minimind2_options INTERFACE MINIMIND_KV_IN_SRAM)
    endif()
endif()
USER_OPTION(minimind2_small_DEMO "Enable the MiniMind UART demo." OFF BOOL)
if (minimind2_small_DEMO)
    if (NOT minimind2_small_INT16_KV OR NOT minimind2_small_PROFILE_STAGES
        OR NOT minimind2_small_CACHE_RESET)
        message(FATAL_ERROR "MiniMind demo requires INT16 KV, profiling, and cache reset")
    endif()
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_DEMO)
endif()
USER_OPTION(minimind2_small_INT16_KV "Use 16-bit persistent KV cache buffers." OFF BOOL)
if (minimind2_small_INT16_KV)
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_INT16_KV)
endif()
USER_OPTION(minimind2_small_PROFILE_STAGES "Measure synchronous Ethos-U driver stages." OFF BOOL)
if (minimind2_small_PROFILE_STAGES)
    if (NOT CPU_PROFILE_ENABLED)
        message(FATAL_ERROR "MiniMind stage profiling requires CPU_PROFILE_ENABLED=ON")
    endif()
    target_compile_definitions(minimind2_options INTERFACE MINIMIND_PROFILE_STAGES)
    target_link_options(minimind2_options INTERFACE "LINKER:--wrap=ethosu_invoke_v3")
    if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "MiniMind Q/DQ profiling requires the Arm LLVM toolchain")
    endif()
    if (minimind2_small_INT16_KV)
        target_link_options(minimind2_options INTERFACE "LINKER:--wrap=_ZN5torch8executor6native9clamp_outERN10executorch7runtime20KernelRuntimeContextERKNS3_7etensor6TensorERKNSt3__28optionalINS6_6ScalarEEESF_RS7_")
    endif()
    target_link_options(minimind2_options INTERFACE
        "LINKER:--wrap=_ZN5torch8executor6native23quantize_per_tensor_outERN10executorch7runtime20KernelRuntimeContextERKNS3_7etensor6TensorEdxxxNS6_10ScalarTypeERS7_"
        "LINKER:--wrap=_ZN5torch8executor6native25dequantize_per_tensor_outERN10executorch7runtime20KernelRuntimeContextERKNS3_7etensor6TensorEdxxxNS6_10ScalarTypeENSt3__28optionalISA_EERS7_"
        "LINKER:--wrap=_ZN8cortex_m6native23quantize_per_tensor_outERN10executorch7runtime20KernelRuntimeContextERKNS2_7etensor6TensorEdxxxNS5_10ScalarTypeERS6_"
        "LINKER:--wrap=_ZN8cortex_m6native25dequantize_per_tensor_outERN10executorch7runtime20KernelRuntimeContextERKNS2_7etensor6TensorEdxxxNS5_10ScalarTypeERS6_"
    )
endif()
target_include_directories(minimind2_options INTERFACE
    "${CMAKE_CURRENT_LIST_DIR}/src")
if (DEFINED minimind2_small_CACHE_OFFSETS)
    target_compile_definitions(minimind2_options INTERFACE
        "MINIMIND_CACHE_OFFSETS=${minimind2_small_CACHE_OFFSETS}")
endif()
list(APPEND ${use_case}_LINK_LIBS minimind2_options ml_framework_et)

if (COMMAND generate_pte_ops_lib)
    generate_pte_ops_lib(
        MODEL_PATH "${${use_case}_MODEL_PATH}"
        LIB_NAME "${use_case}_portable_ops_lib"
        SELECT_OPS_LIST "")
    if (TARGET ${use_case}_portable_ops_lib)
        list(APPEND ${use_case}_LINK_LIBS ${use_case}_portable_ops_lib)
    endif()
endif()

# Bare-metal ATFE libc++ does not implement std::random_device. These portable
# operators are absent from this PTE, so omit their otherwise unconditional
# build from ExecuTorch's generic portable kernel library.
if (TARGET portable_kernels)
    get_target_property(_minimind_portable_sources portable_kernels SOURCES)
    list(FILTER _minimind_portable_sources EXCLUDE REGEX
        "op_(native_dropout|rand|randn)\\.cpp$")
    set_property(TARGET portable_kernels PROPERTY SOURCES
        "${_minimind_portable_sources}")
endif()
