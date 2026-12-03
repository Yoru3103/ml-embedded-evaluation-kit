/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef QR_CODE_BENCHMARK_HPP
#define QR_CODE_BENCHMARK_HPP

#include "QrCodePreProcessing.hpp"
#include "mlek/use_case/yolov8_detection/YoloV8PostProcessing.hpp"
#include "sample_files.h"
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace {
uint64_t BenchmarkCounter(const pmu_counters& snapshot, const char* name)
{
    for (uint32_t i = 0; i < snapshot.num_counters; ++i) {
        if (std::strcmp(snapshot.counters[i].name, name) == 0) {
            return snapshot.counters[i].value;
        }
    }
    return 0;
}
} // namespace

void RunQrCodeBenchmark()
{
    using namespace arm::app;
    info("QR firmware model: %s; built %s %s\n", QRCODE_BENCHMARK_MODEL_NAME, __DATE__, __TIME__);
    QrCodeModel model;
    fwk::iface::MemoryRegion modelMem{qrcode::GetModelPointer(), qrcode::GetModelLen()};
    fwk::iface::MemoryRegion computeMem{activationBuf, sizeof(activationBuf)};
#if defined(MLEK_FWK_EXECUTORCH)
    fwk::et::EtBackendData backend;
#else
    fwk::tflm::TflmBackendData backend;
#endif
    if (!model.Init(computeMem, modelMem, &backend)) {
        printf_err("QR model initialisation failed\n");
        return;
    }
    const auto input          = model.GetInputTensor(0);
    constexpr size_t width    = IMAGE_DATA_W;
    constexpr size_t height   = IMAGE_DATA_H;
    constexpr size_t channels = 4U * 8U + QRCODE_NUM_CLASSES;
    constexpr size_t anchors  = (height / 8U) * (width / 8U) + (height / 16U) * (width / 16U) +
                                (height / 32U) * (width / 32U);
#if defined(QRCODE_BENCHMARK_NHWC_INT8)
    const std::vector<size_t> inputShape{1, height, width, 1};
    const auto inputType = fwk::iface::TensorType::INT8;
    const std::vector<std::vector<size_t>> shapes{{1, height / 8, width / 8, channels},
                                                  {1, height / 16, width / 16, channels},
                                                  {1, height / 32, width / 32, channels},
                                                  {1, 1, anchors}};
#else
    const std::vector<size_t> inputShape{1, 1, height, width};
    const auto inputType = fwk::iface::TensorType::FP32;
    const std::vector<std::vector<size_t>> shapes{{1, channels, height / 8, width / 8},
                                                  {1, channels, height / 16, width / 16},
                                                  {1, channels, height / 32, width / 32},
                                                  {1, 1, anchors}};
#endif
    if (model.GetNumInputs() != 1 || model.GetNumOutputs() != 4 || !input ||
        input->Shape() != inputShape || input->Type() != inputType ||
        get_sample_img_width() != width || get_sample_img_height() != height) {
        printf_err("QR grayscale input does not match the compiled deployment contract\n");
        return;
    }
#if defined(QRCODE_BENCHMARK_INT8_OUTPUT)
    const auto outputType = fwk::iface::TensorType::INT8;
#else
    const auto outputType = fwk::iface::TensorType::FP32;
#endif
    std::vector<std::shared_ptr<fwk::iface::TensorIface>> outputs;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto output = model.GetOutputTensor(i);
        if (!output || output->Shape() != shapes[i] || output->Type() != outputType) {
            printf_err("Unexpected QR output contract at output %zu\n", i);
            return;
        }
        outputs.push_back(output);
    }
    for (uint32_t sample = 0; sample < get_sample_n_elements(); ++sample) {
#if defined(QRCODE_BENCHMARK_NHWC_INT8)
        // PTE CHAR tensors do not carry quantisation metadata. This explicit export
        // contract is scale 1/255, zero point -128, with no CPU input quantise node.
        if (!input->GetData() || input->Bytes() != height * width) {
            printf_err("Invalid INT8 input buffer\n");
            return;
        }
#    if defined(MLEK_FWK_TFLM)
        const auto quant = input->GetQuantParams();
        if (std::abs(quant.scale - 1.0F / 255.0F) > 1e-9F || quant.offset != -128) {
            printf_err("Unexpected INT8 input quantisation\n");
            return;
        }
#    endif
        auto* destination  = input->GetData<int8_t>();
        const auto* source = get_sample_data_ptr(sample);
        for (size_t i = 0; i < height * width; ++i) {
            destination[i] = static_cast<int8_t>(static_cast<int>(source[i]) - 128);
        }
        info("QR input contract: INT8 NHWC [1,%zu,%zu,1], gray-128\n", height, width);
#else
        QrCodePreProcess prepare{input};
        if (!prepare.DoPreProcess(get_sample_data_ptr(sample), height * width)) {
            printf_err("Input preparation failed\n");
            return;
        }
#endif
        std::vector<yolov8_detection::DetectionResult> results;
        const YoloV8PostProcessParams params{width,
                                             height,
                                             QRCODE_NUM_CLASSES,
                                             QRCODE_MAX_DETECTIONS,
                                             QRCODE_SCORE_THRESHOLD,
                                             QRCODE_NMS_THRESHOLD,
                                             true,
                                             8,
                                             true};
        YoloV8NewPostProcess postprocess{outputs, results, params};
        info("Running image %u: %s\n", sample, get_sample_data_filename(sample));
        hal_pmu_reset();
        pmu_counters start{}, invoked{}, complete{}, npu{};
        hal_pmu_get_cpu_counters(&start);
        if (!model.RunInference()) {
            printf_err("Invoke failed\n");
            return;
        }
        hal_pmu_get_cpu_counters(&invoked);
        if (!postprocess.DecodeDetections()) {
            printf_err("Decode failed\n");
            return;
        }
        postprocess.SuppressDetections();
        hal_pmu_get_cpu_counters(&complete);
        // Read NPU PMU after both CPU timestamps, outside the measured intervals.
        hal_pmu_get_counters(&npu);
        const uint64_t npuCycles = BenchmarkCounter(npu, "NPU TOTAL");
        const uint64_t invokeCycles =
            BenchmarkCounter(invoked, "CPU TOTAL") - BenchmarkCounter(start, "CPU TOTAL");
        const uint64_t completeCycles =
            BenchmarkCounter(complete, "CPU TOTAL") - BenchmarkCounter(start, "CPU TOTAL");
        // Keep the normal use-case diagnostics outside all measured intervals.
        std::vector<std::string> labels;
        GetLabelsVector(labels);
        info("Detections: %zu\n", results.size());
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            const char* label =
                result.classId >= 0 && static_cast<size_t>(result.classId) < labels.size()
                    ? labels[result.classId].c_str()
                    : "unknown";
            info("%zu: class=%d label=%s score=%f cx=%f cy=%f w=%f h=%f angle=%f\n",
                 i,
                 result.classId,
                 label,
                 result.score,
                 result.centerX,
                 result.centerY,
                 result.width,
                 result.height,
                 result.angleRadians);
        }
        // FI101 benchmark clock: 50 MHz. Print microseconds without FP formatting.
        const auto print = [](const char* label, uint64_t cycles) {
            std::printf("%s: %" PRIu64 " cycles, %" PRIu64 ".%03" PRIu64 " ms @50MHz\n",
                        label,
                        cycles,
                        cycles / 50000U,
                        (cycles % 50000U) / 50U);
        };
        print("NPU TOTAL", npuCycles);
        print("INVOKE TOTAL", invokeCycles);
        print("INVOKE+POST TOTAL", completeCycles);
        print("POST TOTAL", completeCycles - invokeCycles);
#if defined(MLEK_FWK_EXECUTORCH)
        // These allocators retain their high-water marks across scratch resets.
        model.LogMemoryUsage();
#else
        const size_t arenaUsed = model.GetBackendData().m_pInterpreter->arena_used_bytes();
        info("SRAM tensor arena planned high-water: %zu bytes; reserved: %zu bytes "
             "(includes planned NPU scratch)\n",
             arenaUsed,
             sizeof(activationBuf));
#endif
        info("Model storage: base=%p bytes=%zu; excluded from SRAM arena usage; "
             "heap/stack peaks: unmeasured\n",
             static_cast<void*>(modelMem.data),
             modelMem.size);
    }
    info("QR benchmark completed: %u samples\n", get_sample_n_elements());
    hal_pmu_final();
}
#endif
