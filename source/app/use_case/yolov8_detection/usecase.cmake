# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# Specify supported frameworks using the canonical project values.
set(${use_case}_ML_FRAMEWORK
    "${ML_FRAMEWORK_TFLM}"
    "${ML_FRAMEWORK_EXECUTORCH}")

if (NOT ${ML_FRAMEWORK} IN_LIST ${use_case}_ML_FRAMEWORK)
    set(${use_case}_supports_${ML_FRAMEWORK} OFF)
    return()
endif()

set(${use_case}_supports_${ML_FRAMEWORK} ON)

USER_OPTION(${use_case}_BOX_COORDINATES
    "Single-output box coordinates: auto, normalized, or pixels"
    auto
    STRING)
set(YOLOV8_BOX_COORDINATE_FORMATS auto normalized pixels)
if (NOT ${${use_case}_BOX_COORDINATES} IN_LIST YOLOV8_BOX_COORDINATE_FORMATS)
    message(FATAL_ERROR "yolov8_detection_BOX_COORDINATES must be auto, normalized, or pixels")
endif()
string(TOUPPER "${${use_case}_BOX_COORDINATES}" YOLOV8_BOX_COORDINATE_FORMAT)

set(YOLOV8_CAMERA_INPUT_DEFAULT OFF)
if (FVP_VSI_ENABLED AND NOT BUILD_FVP_TESTS)
    set(YOLOV8_CAMERA_INPUT_DEFAULT ON)
endif()
USER_OPTION(${use_case}_CAMERA_INPUT "Capture YOLOv8 input from the VSI camera"
    ${YOLOV8_CAMERA_INPUT_DEFAULT}
    BOOL)
if (${${use_case}_CAMERA_INPUT} AND NOT FVP_VSI_ENABLED)
    message(FATAL_ERROR "yolov8_detection_CAMERA_INPUT requires FVP_VSI_ENABLED")
endif()

set(YOLOV8_BUTTON_CAPTURE_DEFAULT OFF)
if (TARGET_PLATFORM STREQUAL "mps4" AND ${${use_case}_CAMERA_INPUT} AND NOT BUILD_FVP_TESTS)
    set(YOLOV8_BUTTON_CAPTURE_DEFAULT ON)
endif()
USER_OPTION(${use_case}_BUTTON_CAPTURE "Wait for KEY0 before each YOLOv8 camera capture"
    ${YOLOV8_BUTTON_CAPTURE_DEFAULT}
    BOOL)
if (${${use_case}_BUTTON_CAPTURE})
    if (NOT TARGET_PLATFORM STREQUAL "mps4" OR NOT ${${use_case}_CAMERA_INPUT} OR BUILD_FVP_TESTS)
        message(FATAL_ERROR "yolov8_detection_BUTTON_CAPTURE requires MPS4 camera input")
    endif()
endif()

# Link the platform-independent YOLOv8 API.
list(APPEND ${use_case}_API_LIST "yolov8_detection")

USER_OPTION(
    ${use_case}_PROFILE_POSTPROCESS
    "Include CPU post-processing in the inference profiling window."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_PROFILE_STAGES
    "Record preprocessing, Invoke, postprocessing and framework operator timings."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_DUMP_RAW_OUTPUTS
    "Dump output tensor metadata and bytes to UART after inference and postprocessing."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_INFER_LAYOUT_FROM_SHAPE
    "Infer native NCHW/NHWC axis order from shapes instead of ExecuTorch dim_order."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_MODEL_IN_EXT_FLASH
    "Run model from external flash."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_INPUT_IS_GRAYSCALE
    "Input RGB sample bytes have identical R/G/B components; enable grayscale fast conversion."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_DFL_BINS
    "Bins per DFL distribution (0 infers the count from output channels)."
    0
    STRING)

USER_OPTION(
    ${use_case}_OBB
    "Decode the fourth output as raw OBB angle logits with rotated NMS."
    ON
    BOOL)

USER_OPTION(
    ${use_case}_MAX_DETECTIONS
    "Maximum number of detections after NMS."
    20
    STRING)

USER_OPTION(
    ${use_case}_SCORE_THRESHOLD
    "Detection score threshold."
    0.25
    STRING)

USER_OPTION(
    ${use_case}_NMS_THRESHOLD
    "NMS IoU threshold."
    0.45
    STRING)

USER_OPTION(
    ${use_case}_DISPLAY_DOWNSCALE
    "LCD image downscale factor."
    2
    STRING)

if ("${ML_FRAMEWORK}" STREQUAL "${ML_FRAMEWORK_TFLM}")
    set(DEFAULT_MODEL_PATH
        ${RESOURCES_PATH}/gesture_detection/tflm_${ETHOS_U_NPU_MEMORY_MODE}/best_int8_vela.tflite)
    set(DEFAULT_ACTIVATION_BUF_SZ 0x00400000)
elseif ("${ML_FRAMEWORK}" STREQUAL "${ML_FRAMEWORK_EXECUTORCH}")
    set(DEFAULT_MODEL_PATH
        ${RESOURCES_PATH}/gesture_detection/pte_${ETHOS_U_NPU_MEMORY_MODE}/best.pte)
    # Method memory is separate from the temporary pool that holds NPU scratch.
    # Its default section follows the memory mode; the option below can force DDR.
    set(DEFAULT_ACTIVATION_BUF_SZ 0x00300000)
endif()

# Both frameworks use the checked-in gesture samples by default. Custom models
# can override the model, labels, samples, image size and class count below.
set(DEFAULT_LABELS_PATH ${CMAKE_SOURCE_DIR}/resources/gesture_detection/labels.txt)
set(DEFAULT_FILE_PATH ${CMAKE_SOURCE_DIR}/resources/gesture_detection/samples)
set(DEFAULT_IMAGE_SIZE 320)
set(DEFAULT_NUM_CLASSES 10)

USER_OPTION(
    ${use_case}_IMAGE_SIZE
    "YOLOv8 input image width and height."
    ${DEFAULT_IMAGE_SIZE}
    STRING)

USER_OPTION(
    ${use_case}_IMAGE_RESIZE_MODE
    "Resize mode for generated YOLOv8 images: crop or letterbox."
    crop
    STRING)
set(YOLOV8_IMAGE_RESIZE_MODES crop letterbox)
if (NOT "${${use_case}_IMAGE_RESIZE_MODE}" IN_LIST YOLOV8_IMAGE_RESIZE_MODES)
    message(FATAL_ERROR "yolov8_detection_IMAGE_RESIZE_MODE must be crop or letterbox")
endif()

USER_OPTION(
    ${use_case}_NUM_CLASSES
    "Number of YOLOv8 classes."
    ${DEFAULT_NUM_CLASSES}
    STRING)

USER_OPTION(
    ${use_case}_ACTIVATION_BUF_SZ
    "Tensor arena size."
    ${DEFAULT_ACTIVATION_BUF_SZ}
    STRING)

USER_OPTION(
    ${use_case}_ET_METHOD_MEMORY_IN_DDR
    "Place ExecuTorch method memory in DDR, separately from NPU scratch."
    OFF
    BOOL)

USER_OPTION(
    ${use_case}_MODEL_PATH
    "YOLOv8 TFLite or ExecuTorch PTE model."
    ${DEFAULT_MODEL_PATH}
    FILEPATH)

USER_OPTION(
    ${use_case}_FILE_PATH
    "Directory containing input images, or a path to one input image."
    ${DEFAULT_FILE_PATH}
    PATH_OR_FILE)

USER_OPTION(
    ${use_case}_LABELS_YAML_FILE
    "Ultralytics dataset YAML or one-label-per-line text file."
    ${DEFAULT_LABELS_PATH}
    FILEPATH)

if (COMMAND generate_pte_ops_lib AND
    "${ML_FRAMEWORK}" STREQUAL "${ML_FRAMEWORK_EXECUTORCH}")
    generate_pte_ops_lib(
        MODEL_PATH      "${${use_case}_MODEL_PATH}"     # Path to the model PTE
        LIB_NAME        "${use_case}_portable_ops_lib"  # Library target name
        SELECT_OPS_LIST "")                             # Always included ops list

    # If the target is generated, request it to be linked for this use case.
    if (TARGET ${use_case}_portable_ops_lib)
        set(${use_case}_LINK_LIBS ${use_case}_portable_ops_lib)
    endif()
endif()

if (NOT EXISTS "${${use_case}_LABELS_YAML_FILE}")
    message(FATAL_ERROR
        "YOLOv8 labels file not found: ${${use_case}_LABELS_YAML_FILE}")
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${${use_case}_LABELS_YAML_FILE}")

set(YOLOV8_LABELS_TXT_FILE "${SRC_GEN_DIR}/yolov8_labels.txt")
file(WRITE "${YOLOV8_LABELS_TXT_FILE}" "")

get_filename_component(YOLOV8_LABELS_EXTENSION
    "${${use_case}_LABELS_YAML_FILE}" EXT)
string(TOLOWER "${YOLOV8_LABELS_EXTENSION}" YOLOV8_LABELS_EXTENSION)

if (YOLOV8_LABELS_EXTENSION STREQUAL ".txt")
    file(STRINGS "${${use_case}_LABELS_YAML_FILE}" YOLOV8_LABEL_NAMES)
    list(LENGTH YOLOV8_LABEL_NAMES YOLOV8_LABEL_COUNT)

    if (NOT YOLOV8_LABEL_COUNT EQUAL ${${use_case}_NUM_CLASSES})
        message(FATAL_ERROR
            "Expected ${${use_case}_NUM_CLASSES} labels in "
            "${${use_case}_LABELS_YAML_FILE}, found ${YOLOV8_LABEL_COUNT}")
    endif()

    foreach(YOLOV8_LABEL_NAME IN LISTS YOLOV8_LABEL_NAMES)
        string(STRIP "${YOLOV8_LABEL_NAME}" YOLOV8_LABEL_NAME)
        file(APPEND "${YOLOV8_LABELS_TXT_FILE}" "${YOLOV8_LABEL_NAME}\n")
    endforeach()
else()
    file(STRINGS "${${use_case}_LABELS_YAML_FILE}" YOLOV8_LABEL_LINES
        REGEX "^[ \t]*[0-9]+:[ \t]+.+$")

    list(LENGTH YOLOV8_LABEL_LINES YOLOV8_LABEL_COUNT)
    if (NOT YOLOV8_LABEL_COUNT EQUAL ${${use_case}_NUM_CLASSES})
        message(FATAL_ERROR
            "Expected ${${use_case}_NUM_CLASSES} labels in "
            "${${use_case}_LABELS_YAML_FILE}, found ${YOLOV8_LABEL_COUNT}")
    endif()

    set(YOLOV8_EXPECTED_CLASS_ID 0)
    foreach(YOLOV8_LABEL_LINE IN LISTS YOLOV8_LABEL_LINES)
        string(REGEX MATCH
            "^[ \t]*([0-9]+):[ \t]*(.+)$"
            YOLOV8_LABEL_MATCH
            "${YOLOV8_LABEL_LINE}")
        set(YOLOV8_CLASS_ID "${CMAKE_MATCH_1}")
        set(YOLOV8_CLASS_NAME "${CMAKE_MATCH_2}")
        string(STRIP "${YOLOV8_CLASS_NAME}" YOLOV8_CLASS_NAME)

        if (NOT YOLOV8_CLASS_ID EQUAL YOLOV8_EXPECTED_CLASS_ID)
            message(FATAL_ERROR
                "YOLOv8 label IDs must be contiguous from zero; expected "
                "${YOLOV8_EXPECTED_CLASS_ID}, found ${YOLOV8_CLASS_ID}")
        endif()

        file(APPEND "${YOLOV8_LABELS_TXT_FILE}" "${YOLOV8_CLASS_NAME}\n")
        math(EXPR YOLOV8_EXPECTED_CLASS_ID "${YOLOV8_EXPECTED_CLASS_ID} + 1")
    endforeach()
endif()

generate_images_code(
    "${${use_case}_FILE_PATH}"
    ${SAMPLES_GEN_DIR}
    "${${use_case}_IMAGE_SIZE}"
    RESIZE_MODE "${${use_case}_IMAGE_RESIZE_MODE}")

set(${use_case}_LABELS_CPP_FILE Labels)
generate_labels_code(
    INPUT "${YOLOV8_LABELS_TXT_FILE}"
    DESTINATION_SRC ${SRC_GEN_DIR}
    DESTINATION_HDR ${INC_GEN_DIR}
    OUTPUT_FILENAME "${${use_case}_LABELS_CPP_FILE}")

generate_model_code(
    MODEL_PATH ${${use_case}_MODEL_PATH}
    DESTINATION ${SRC_GEN_DIR}
    NAMESPACE "arm" "app" "yolov8_detection")

set(${use_case}_COMPILE_DEFS
    "YOLOV8_BOX_COORDINATES=BoxCoordinateFormat::${YOLOV8_BOX_COORDINATE_FORMAT}"
    "YOLOV8_CAMERA_INPUT=$<BOOL:${${use_case}_CAMERA_INPUT}>"
    "YOLOV8_BUTTON_CAPTURE=$<BOOL:${${use_case}_BUTTON_CAPTURE}>"
    "YOLOV8_INPUT_IS_GRAYSCALE=$<BOOL:${${use_case}_INPUT_IS_GRAYSCALE}>"
    "YOLOV8_INFER_LAYOUT_FROM_SHAPE=$<BOOL:${${use_case}_INFER_LAYOUT_FROM_SHAPE}>"
    "YOLOV8_DFL_BINS=${${use_case}_DFL_BINS}"
    "YOLOV8_OBB=$<BOOL:${${use_case}_OBB}>"
    "YOLOV8_PROFILE_POSTPROCESS=$<BOOL:${${use_case}_PROFILE_POSTPROCESS}>"
    "YOLOV8_PROFILE_STAGES=$<BOOL:${${use_case}_PROFILE_STAGES}>"
    "YOLOV8_DUMP_RAW_OUTPUTS=$<BOOL:${${use_case}_DUMP_RAW_OUTPUTS}>"
    "YOLOV8_ET_METHOD_MEMORY_IN_DDR=$<BOOL:${${use_case}_ET_METHOD_MEMORY_IN_DDR}>"
    "YOLOV8_NUM_CLASSES=${${use_case}_NUM_CLASSES}"
    "YOLOV8_MAX_DETECTIONS=${${use_case}_MAX_DETECTIONS}"
    "YOLOV8_SCORE_THRESHOLD=${${use_case}_SCORE_THRESHOLD}F"
    "YOLOV8_NMS_THRESHOLD=${${use_case}_NMS_THRESHOLD}F"
    "YOLOV8_DISPLAY_DOWNSCALE=${${use_case}_DISPLAY_DOWNSCALE}")
