/*
 * SPDX-FileCopyrightText: Copyright 2021-2022, 2024-2026 Arm Limited and/or its
 * affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "UseCaseHandler.hpp"
#include "mlek/common/Classifier.hpp"
#include "mlek/common/ImageUtils.hpp"
#include "UseCaseCommonUtils.hpp"
#include "mlek/fwk/tflm/VisualWakeWordModel.hpp"
#include "mlek/use_case/vww/VisualWakeWordProcessing.hpp"
#include "hal.h"
#include "mlek/log/log_macros.h"

#if defined(VWW_INPUT_SEMIHOST)
#    include "../../../image_demo/include/ImageRequest.hpp"
#    include "BufAttributes.hpp"

#    include <cinttypes>
#    include <cstdio>
#endif

#include <algorithm>
#include <cstdint>

namespace arm {
namespace app {

#if defined(VWW_INPUT_SEMIHOST)
    namespace {
        static uint8_t s_runtimeImage[VWW_INPUT_SIZE * VWW_INPUT_SIZE * 3] IFM_BUF_ATTRIBUTE;
    }
#endif

    /* Visual Wake Word inference handler. */
    bool ClassifyImageHandler(ApplicationContext& ctx)
    {
        auto& profiler = ctx.Get<Profiler&>("profiler");
        auto& model    = ctx.Get<fwk::iface::Model&>("model");

        constexpr uint32_t dataPsnImgDownscaleFactor = 1;
        constexpr uint32_t dataPsnImgStartX          = 10;
        constexpr uint32_t dataPsnImgStartY          = 35;

        constexpr uint32_t dataPsnTxtInfStartX = 150;
        constexpr uint32_t dataPsnTxtInfStartY = 40;

        if (!model.IsInited()) {
            printf_err("Model is not initialised! Terminating processing.\n");
            return false;
        }

        auto inputTensor      = model.GetInputTensor(0);
        auto outputTensor     = model.GetOutputTensor(0);
        const auto inputShape = inputTensor->Shape();
        if (inputShape.empty()) {
            printf_err("Invalid input tensor dims\n");
            return false;
        } else if (inputShape.size() < 4) {
            printf_err("Input tensor dimension should be = 4\n");
            return false;
        }

        /* Get input shape for displaying the image. */
        const uint32_t nCols =
            inputShape[arm::app::fwk::tflm::VisualWakeWordModel::ms_inputColsIdx];
        const uint32_t nRows =
            inputShape[arm::app::fwk::tflm::VisualWakeWordModel::ms_inputRowsIdx];
        if (arm::app::fwk::tflm::VisualWakeWordModel::ms_inputChannelsIdx >=
            static_cast<uint32_t>(inputShape.size())) {
            printf_err("Invalid channel index.\n");
            return false;
        }

        /* We expect RGB images to be provided. */
        const uint32_t displayChannels = 3;

        /* Set up pre and post-processing. */
        VisualWakeWordPreProcess preProcess = VisualWakeWordPreProcess(inputTensor);

        std::vector<ClassificationResult> results;
        VisualWakeWordPostProcess postProcess =
            VisualWakeWordPostProcess(outputTensor,
                                      ctx.Get<Classifier&>("classifier"),
                                      ctx.Get<std::vector<std::string>&>("labels"),
                                      results);
#if defined(VWW_INPUT_SEMIHOST)
        if (nCols != VWW_INPUT_SIZE || nRows != VWW_INPUT_SIZE) {
            printf_err("VWW_ERROR input dimensions mismatch\n");
            return false;
        }
        constexpr size_t imageBytes = static_cast<size_t>(VWW_INPUT_SIZE) * VWW_INPUT_SIZE * 3;
        uint32_t previous = 0;
        bool havePrevious = false;
        info("VWW_READY width=%" PRIu32 " height=%" PRIu32 "\n", nCols, nRows);
#else
        hal_camera_init();
        auto bCamera = hal_camera_configure(nCols,
            nRows,
            HAL_CAMERA_MODE_SINGLE_FRAME,
            HAL_CAMERA_COLOUR_FORMAT_RGB888);
        if (!bCamera) {
            printf_err("Failed to configure camera.\n");
            return false;
        }
#endif

        while (true) {
#ifdef INTERACTIVE_MODE
            AwaitUserInput(); // Wait for user input before moving forward.
#endif /* INTERACTIVE_MODE */

            /* Strings for presentation/logging. */
            std::string str_inf{"Running inference... "};
#if defined(VWW_INPUT_SEMIHOST)
            uint32_t request = 0;
            for (;;) {
                FILE* file = std::fopen("vww-input.bin", "rb");
                if (file) {
                    const auto status = image_demo::ReadRequest(file,
                                                                nCols,
                                                                nRows,
                                                                {"VWW1", displayChannels},
                                                                s_runtimeImage,
                                                                sizeof(s_runtimeImage),
                                                                havePrevious,
                                                                previous,
                                                                request);
                    std::fclose(file);
                    if (status == image_demo::ReadStatus::ERROR) {
                        printf_err("VWW_ERROR INPUT (length, dimensions or CRC)\n");
                        return false;
                    }
                    if (status == image_demo::ReadStatus::READY) {
                        break;
                    }
                }
                for (volatile uint32_t delay = 0; delay < 1000000U; ++delay) {}
            }
            previous = request;
            havePrevious = true;
            const uint8_t* imgSrc = s_runtimeImage;
            const size_t capturedFrameSize = imageBytes;
            info("VWW_REQUEST id=%" PRIu32 "\n", request);
#else
            hal_display_clear(COLOR_BLACK);
            hal_camera_start();
            uint32_t capturedFrameSize = 0;
            const uint8_t* imgSrc = hal_camera_get_captured_frame(&capturedFrameSize);
            if (!imgSrc || !capturedFrameSize) {
                break;
            }
#endif

            hal_display_clear(COLOR_BLACK);

            /* Display this image on the LCD. */
            hal_display_show_image(imgSrc,
                                   nCols,
                                   nRows,
                                   displayChannels,
                                   dataPsnImgStartX,
                                   dataPsnImgStartY,
                                   dataPsnImgDownscaleFactor);

            /* Display message on the LCD - inference running. */
            hal_display_show_text(
                str_inf.c_str(), str_inf.size(), dataPsnTxtInfStartX, dataPsnTxtInfStartY, 0);

            const size_t imgSz =
                std::min(static_cast<size_t>(inputTensor->Bytes()), capturedFrameSize);

            /* Run the pre-processing, inference and post-processing. */
            if (!preProcess.DoPreProcess(imgSrc, imgSz)) {
                printf_err("Pre-processing failed.");
                return false;
            }

            if (!RunInference(model, profiler)) {
                printf_err("Inference failed.");
                return false;
            }

            if (!postProcess.DoPostProcess()) {
                printf_err("Post-processing failed.");
                return false;
            }

            /* Erase. */
            str_inf = std::string(str_inf.size(), ' ');
            hal_display_show_text(
                str_inf.c_str(), str_inf.size(), dataPsnTxtInfStartX, dataPsnTxtInfStartY, 0);

            /* Add results to context for access outside handler. */
            ctx.Set<std::vector<ClassificationResult>>("results", results);

#if VERIFY_TEST_OUTPUT
            arm::app::DumpTensor(outputTensor);
#endif /* VERIFY_TEST_OUTPUT */

            if (!PresentInferenceResult(results)) {
                return false;
            }
            profiler.PrintProfilingResult();
#if defined(VWW_INPUT_SEMIHOST)
            if (results.empty()) {
                info("VWW_RESULT id=%" PRIu32 " count=0\n", request);
            } else {
                const auto& result = results.front();
                info("VWW_RESULT id=%" PRIu32 " count=%zu label=%s score=%f\n",
                     request,
                     results.size(),
                     result.m_label.c_str(),
                     result.m_normalisedVal);
            }
#endif
        }
        return true;
    }

} /* namespace app */
} /* namespace arm */
