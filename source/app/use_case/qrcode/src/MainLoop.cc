/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "BufAttributes.hpp"
#include "Labels.hpp"
#include "OutputDequantizationProfiler.hpp"
#include "UseCaseCommonUtils.hpp"
#include "UseCaseHandler.hpp"
#if defined(QRCODE_CONTRACT_HEADER) && !defined(QRCODE_PERF_ONLY)
#    include QRCODE_CONTRACT_HEADER
#    include "QrCodeImageRequest.hpp"
#    include <cinttypes>
#endif

#if defined(MLEK_FWK_TFLM)
#    include "mlek/fwk/tflm/YoloV8Model.hpp"
using QrCodeModel = arm::app::fwk::tflm::YoloV8Model;
#elif defined(MLEK_FWK_EXECUTORCH)
#    include "mlek/fwk/executorch/EtModel.hpp"
using QrCodeModel = arm::app::fwk::et::EtModel;
#else
#    error "A supported ML framework must be selected for QR-code detection."
#endif

#include "mlek/log/log_macros.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if QRCODE_COMMAND_IN_SRAM
#    include "ethosu_driver.h"

#    include <cinttypes>
#    include <cstring>

extern "C" decltype(ethosu_invoke_v3) __real_ethosu_invoke_v3;

extern "C" int __wrap_ethosu_invoke_v3(ethosu_driver* driver,
                                       const void* payload,
                                       int payloadSize,
                                       uint64_t* baseAddresses,
                                       const size_t* baseSizes,
                                       int baseCount,
                                       void* userArg)
{
    static uint8_t s_commandPayload[64 * 1024] ACTIVATION_BUF_ATTRIBUTE;
    if (payloadSize <= 0 || static_cast<size_t>(payloadSize) > sizeof(s_commandPayload)) {
        printf_err("Ethos-U command payload exceeds the SRAM staging buffer: %d bytes\n",
                   payloadSize);
        return -1;
    }

    std::memcpy(s_commandPayload, payload, static_cast<size_t>(payloadSize));
    info("Ethos-U command payload staged in SRAM: %d bytes\n", payloadSize);
    const int result = __real_ethosu_invoke_v3(
        driver, s_commandPayload, payloadSize, baseAddresses, baseSizes, baseCount, userArg);
    if (result == 0) {
        // U85 BASE register offsets in 32-bit words. The driver logs faults before reset.
        constexpr size_t kStatus    = 0x0004 / sizeof(uint32_t);
        constexpr size_t kQread     = 0x0018 / sizeof(uint32_t);
        constexpr size_t kQsize     = 0x0020 / sizeof(uint32_t);
        constexpr size_t kQconfig   = 0x001C / sizeof(uint32_t);
        constexpr size_t kRegionCfg = 0x003C / sizeof(uint32_t);
        constexpr size_t kMemAttr0  = 0x0040 / sizeof(uint32_t);
        const auto* registers       = reinterpret_cast<const volatile uint32_t*>(driver->dev.reg);
        info("Ethos-U completion: STATUS=0x%08" PRIx32 " QREAD=%" PRIu32 " QSIZE=%" PRIu32 "\n",
             registers[kStatus],
             registers[kQread],
             registers[kQsize]);
        info("Ethos-U route: QCONFIG=0x%08" PRIx32 " REGIONCFG=0x%08" PRIx32
             " MEM_ATTR_0=0x%08" PRIx32 "\n",
             registers[kQconfig],
             registers[kRegionCfg],
             registers[kMemAttr0]);
    }
    return result;
}
#endif

namespace arm::app {

#if defined(MLEK_FWK_EXECUTORCH) && QRCODE_ET_METHOD_MEMORY_IN_DDR && \
    !defined(MLEK_DISABLE_SECTION_ATTRIBUTES)
static uint8_t activationBuf[ACTIVATION_BUF_SZ] MAKE_ATTRIBUTE(section("activation_buf_dram"));
#else
static uint8_t activationBuf[ACTIVATION_BUF_SZ] ACTIVATION_BUF_ATTRIBUTE;
#endif

namespace qrcode {
    extern uint8_t* GetModelPointer();
    extern size_t GetModelLen();
} /* namespace qrcode */

} /* namespace arm::app */

#if defined(QRCODE_PERF_ONLY)
#    include "QrCodeBenchmark.hpp"
#endif

void MainLoop()
{
#if defined(QRCODE_PERF_ONLY)
    RunQrCodeBenchmark();
#else
    arm::app::OutputDequantizationProfiler outputProfiler{arm::app::qrcode::GetModelPointer()};
    QrCodeModel model;
    arm::app::fwk::iface::MemoryRegion modelMem{arm::app::qrcode::GetModelPointer(),
                                                arm::app::qrcode::GetModelLen()};
    arm::app::fwk::iface::MemoryRegion computeMem{arm::app::activationBuf,
                                                  sizeof(arm::app::activationBuf)};
#    if defined(MLEK_FWK_TFLM)
    arm::app::fwk::tflm::TflmBackendData backendData;
#        if defined(CPU_PROFILE_ENABLED)
    backendData.m_pProfiler = &outputProfiler;
#        endif
#    else
    arm::app::fwk::et::EtBackendData backendData;
#        if defined(CPU_PROFILE_ENABLED)
    backendData.m_eventTracer = &outputProfiler;
#        endif
#    endif
    if (!model.Init(computeMem, modelMem, &backendData)) {
        printf_err("Failed to initialise QR-code model\n");
        return;
    }

    arm::app::ApplicationContext context;
    arm::app::Profiler profiler{"qrcode"};
    context.Set<arm::app::Profiler&>("profiler", profiler);
    context.Set<arm::app::fwk::iface::Model&>("model", model);
    context.Set<arm::app::OutputDequantizationProfiler&>("outputProfiler", outputProfiler);

    std::vector<std::string> labels;
    GetLabelsVector(labels);
    context.Set<const std::vector<std::string>&>("labels", labels);

    const bool success = arm::app::QrCodeHandler(context);
    info("Main loop terminated %s.\n", success ? "successfully" : "with failure");
#endif
}
