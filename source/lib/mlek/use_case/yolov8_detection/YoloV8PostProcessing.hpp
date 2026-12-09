/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef YOLOV8_POST_PROCESSING_HPP
#define YOLOV8_POST_PROCESSING_HPP

#include "mlek/common/BaseProcessing.hpp"
#include "mlek/fwk/iface/Tensor.hpp"
#include "mlek/use_case/yolov8_detection/DetectionResult.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace arm::app {

enum class BoxCoordinateFormat { AUTO, NORMALIZED, PIXELS };

struct YoloV8PostProcessParams {
    uint32_t imageWidth{0};
    uint32_t imageHeight{0};
    uint32_t numClasses{80};
    uint32_t maxDetections{20};
    float scoreThreshold{0.25F};
    float nmsThreshold{0.45F};
    bool angleIsLogits{true}; /**< Raw angles map to (sigmoid(value) - 0.25) * pi. */
    uint32_t dflBins{0};      /**< Zero derives the bin count from the feature-map channels. */
    bool orientedBoxes{true}; /**< False interprets the fourth output as objectness. */
    BoxCoordinateFormat boxCoordinates{BoxCoordinateFormat::AUTO};
};

class YoloV8PostProcess : public BasePostProcess {
public:
    YoloV8PostProcess(const std::shared_ptr<fwk::iface::TensorIface>& outputTensor,
                      std::vector<yolov8_detection::DetectionResult>& results,
                      const YoloV8PostProcessParams& params);

    bool DoPostProcess() override;

private:
    std::shared_ptr<fwk::iface::TensorIface> m_outputTensor;
    std::vector<yolov8_detection::DetectionResult>& m_results;
    YoloV8PostProcessParams m_params;
};

/**
 * @brief Screens INT8 class scores and dequantizes boxes for class-aware NMS.
 *
 * Without a grid, the model exposes [1,4,N] normalized XYWH and [1,C,N]
 * probabilities. With a [1,3,N] FP32 grid of anchor X, anchor Y and stride,
 * the first output contains DFL distances to decode after score screening.
 */
class YoloV8SplitInt8PostProcess : public BasePostProcess {
public:
    YoloV8SplitInt8PostProcess(const std::shared_ptr<fwk::iface::TensorIface>& boxes,
                              const std::shared_ptr<fwk::iface::TensorIface>& scores,
                              std::vector<yolov8_detection::DetectionResult>& results,
                              const YoloV8PostProcessParams& params,
                              const std::shared_ptr<fwk::iface::TensorIface>& decodeGrid = nullptr);

    bool DoPostProcess() override;

private:
    std::shared_ptr<fwk::iface::TensorIface> m_boxes;
    std::shared_ptr<fwk::iface::TensorIface> m_scores;
    std::shared_ptr<fwk::iface::TensorIface> m_decodeGrid;
    std::vector<yolov8_detection::DetectionResult>& m_results;
    YoloV8PostProcessParams m_params;
};

/**
 * @brief Post-processes the four-output YOLOv8 DFL model.
 *
 * The model has three feature maps containing four DFL distributions followed by
 * class logits, optionally plus one concatenated angle output. The DFL bin count
 * is derived from the feature-map channels and the configured class count.
 */
class YoloV8NewPostProcess : public BasePostProcess {
public:
    YoloV8NewPostProcess(const std::vector<std::shared_ptr<fwk::iface::TensorIface>>& outputTensors,
                         std::vector<yolov8_detection::DetectionResult>& results,
                         const YoloV8PostProcessParams& params,
                         bool useTensorLayout = false);

    bool DoPostProcess() override;

    /** Decode candidates above the class threshold, without suppression. */
    bool DecodeDetections();

    /** Apply class-aware NMS to the last successfully decoded candidates. */
    void SuppressDetections();

private:
    struct LookupTables {
        fwk::iface::QuantParams quant;
        fwk::iface::TensorType type{fwk::iface::TensorType::INVALID};
        std::vector<float> exponentials;
        std::vector<float> probabilities;

        void
        Update(const fwk::iface::QuantParams& params, fwk::iface::TensorType tensorType, bool dfl);
    };

    std::vector<std::shared_ptr<fwk::iface::TensorIface>> m_outputTensors;
    std::vector<yolov8_detection::DetectionResult>& m_results;
    YoloV8PostProcessParams m_params;
    std::vector<yolov8_detection::DetectionResult> m_candidates;
    bool m_rotatedNms{false};
    bool m_useTensorLayout{false};
    std::array<LookupTables, 4> m_lookups;
};

} /* namespace arm::app */

#endif /* YOLOV8_POST_PROCESSING_HPP */
