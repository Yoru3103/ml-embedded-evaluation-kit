/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "InferenceTiming.hpp"

#include <cinttypes>
#include <cstring>

namespace arm::app::inference_timing {
namespace {

void PrintCpuTiming(const char* stage, uint64_t cycles, uint32_t cpuHz)
{
    info("Profile for %s:\n", stage);
    info("CPU TOTAL: %" PRIu64 " cycles\n", cycles);
    if (cpuHz != 0) {
        constexpr uint64_t microsecondsPerSecond = 1000000;
        const auto whole = cycles / cpuHz;
        const auto fraction = (cycles % cpuHz) * microsecondsPerSecond / cpuHz;
        info("DURATION: %" PRIu64 " us\n", whole * microsecondsPerSecond + fraction);
    }
}

} /* namespace */

bool ReadCpuCycles(uint64_t& cycles)
{
    pmu_counters counters{};
    hal_pmu_get_cpu_counters(&counters);
    if (!counters.initialised) {
        return false;
    }
    for (uint32_t index = 0; index < counters.num_counters; ++index) {
        const auto& counter = counters.counters[index];
        if (std::strcmp(counter.name, "CPU TOTAL") == 0) {
            cycles = counter.value;
            return true;
        }
    }
    return false;
}

void PrintProfile(uint64_t preprocessCycles,
                  uint64_t invokeCycles,
                  uint64_t postprocessCycles,
                  const pmu_counters& npuStart,
                  const pmu_counters& npuEnd)
{
    const uint32_t cpuHz = MLEK_PROFILE_CPU_CLOCK();
    PrintCpuTiming("Preprocess", preprocessCycles, cpuHz);
    PrintCpuTiming("Inference", invokeCycles, cpuHz);
    if (npuStart.initialised && npuEnd.initialised && npuStart.num_counters == npuEnd.num_counters) {
        for (uint32_t index = 0; index < npuEnd.num_counters; ++index) {
            const auto& first = npuStart.counters[index];
            const auto& last  = npuEnd.counters[index];
            if (std::strncmp(last.name, "NPU ", 4) == 0 && std::strcmp(first.name, last.name) == 0 &&
                last.value >= first.value) {
                info("%s: %" PRIu64 " %s\n", last.name, last.value - first.value, last.unit);
            }
        }
    }
    PrintCpuTiming("Postprocess", postprocessCycles, cpuHz);
    PrintCpuTiming("Total", preprocessCycles + invokeCycles + postprocessCycles, cpuHz);
}

} /* namespace arm::app::inference_timing */
