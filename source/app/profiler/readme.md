# Profiler

This is a CMake static library that exposes a C++ API for a very simple logging based profiler implementation. It
depends on the hardware abstraction layer's platform drivers to get performance measurement counters (PMU) from the
platform. It makes no assumptions about the type of data these counters might contain and therefore each individual
platform is free to implement their own flavour. It works on the principle that each counter capsule will have one, or
several, 64-bit counters which are used to maintain rolling statistics.

## Shared inference stage timing

Use `-InferenceStageProfiling` with the Windows `Firmware` build profile, or pass
`-DMLEK_INFERENCE_STAGE_PROFILING=ON -DCPU_PROFILE_ENABLED=ON` to CMake on MPS4 or MPS3.
The option is off by default. `qrcode` and `yolov8_detection` call
`ProfileInferenceStages`. The latter covers Gesture-33 and COCO. The helper
reports the following sections per image and PMU pass.

| Section | Timing boundary |
|---------|-----------------|
| `Preprocess` | The use case's input preprocessing call. |
| `Inference` | The framework's `RunInference()` call, including delegate wait and model-side CPU operations. |
| `Postprocess` | Decode and apply detections suppression. |
| `Total` | Sum of the three CPU intervals, excluding gaps between stages. |

Each section reports `CPU TOTAL` in cycles and `DURATION` in microseconds. The
helper converts the cycle difference with the platform core clock. The NPU PMU
values appear in the `Inference` section and retain their event names and units.
Image capture, LCD drawing, result printing, and operator-level profiling hooks
sit outside this timing mode. With the option off, the use cases use their
existing timing paths.

To adopt the shared format in a new use case, include `InferenceTiming.hpp` when
`MLEK_INFERENCE_STAGE_PROFILING` is defined. Call `ProfileInferenceStages` with
three callbacks that return `bool`, in order: input preparation, model invocation,
and postprocessing. The invocation callback must return after model execution
completes. The helper owns the timer reset, PMU snapshots, and finalization.
Avoid nested legacy profiling around these callbacks.

On U85, `-PmuGroup BW` selects a single group and `-PmuGroup ALL` selects the
available group table. For an ALL sweep, a use case loops over
`hal_pmu_group_count()` and calls `hal_pmu_begin_pass(pass)` before each profiled
inference. Replay the same input and initial model state on every pass. QRCode
and YOLOv8 detection provide this loop for embedded images. The HAL prints
`PMU_GROUP_BEGIN`; compare results from matching groups.
