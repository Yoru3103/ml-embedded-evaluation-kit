/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef MLEK_INFERENCE_TIMING_HPP
#define MLEK_INFERENCE_TIMING_HPP

#include "hal.h"
#include "mlek/log/log_macros.h"

namespace arm::app {
namespace inference_timing {

bool ReadCpuCycles(uint64_t& cycles);
void PrintProfile(uint64_t preprocessCycles,
                  uint64_t invokeCycles,
                  uint64_t postprocessCycles,
                  const pmu_counters& npuStart,
                  const pmu_counters& npuEnd);

} /* namespace inference_timing */

/** Measure the three application stages and report NPU counters for Invoke. */
template <typename Preprocess, typename Invoke, typename Postprocess>
bool ProfileInferenceStages(Preprocess preprocess, Invoke invoke, Postprocess postprocess)
{
    const auto measure = [](auto& run, uint64_t& cycles, const char* name) {
        uint64_t start = 0;
        uint64_t end   = 0;
        if (!inference_timing::ReadCpuCycles(start) || !run() ||
            !inference_timing::ReadCpuCycles(end) || end < start) {
            printf_err("Stage failed: %s\n", name);
            return false;
        }
        cycles = end - start;
        return true;
    };

    uint64_t preprocessCycles = 0;
    uint64_t invokeCycles      = 0;
    uint64_t postprocessCycles = 0;
    hal_pmu_reset();
    if (!measure(preprocess, preprocessCycles, "Preprocess")) {
        hal_pmu_final();
        return false;
    }

    pmu_counters npuStart{};
    pmu_counters npuEnd{};
    hal_pmu_get_counters(&npuStart);
    const bool invokeSucceeded = measure(invoke, invokeCycles, "Inference");
    if (invokeSucceeded) {
        hal_pmu_get_counters(&npuEnd);
    }
    hal_pmu_final();
    if (!invokeSucceeded || !measure(postprocess, postprocessCycles, "Postprocess")) {
        return false;
    }

    inference_timing::PrintProfile(preprocessCycles, invokeCycles, postprocessCycles, npuStart, npuEnd);
    return true;
}

} /* namespace arm::app */
#endif /* MLEK_INFERENCE_TIMING_HPP */
