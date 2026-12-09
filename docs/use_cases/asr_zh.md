# Chinese ASR with streaming Zipformer CTC

## 统一 CLI 使用指南

从仓库根目录执行命令。环境与工具路径见 [统一 CLI 手册](../sections/unified_cli.md)，预设来自 [`asr_zh.toml`](../../configs/usecases/asr_zh.toml)。

### 预设与功能

| 预设 | 框架 | 内存模式 | 目标 | 输入或功能 | 模型来源 |
| --- | --- | --- | --- | --- | --- |
| `zh_fvp_dedicated`（默认） | ExecuTorch | Dedicated 768 KiB | FVP | 中文静态 WAV | 自备预编译 PTE |
| `zh_fpga_dedicated` | ExecuTorch | Dedicated 768 KiB | MPS4 FPGA | 中文静态 WAV | 自备预编译 PTE |
| `zh_int8_state_shared` | ExecuTorch | Shared | FVP | 中文静态 WAV，INT8 状态 | 自备预编译 PTE |
| `bilingual_fvp_dedicated` | ExecuTorch | Dedicated 1024 KiB | FVP | 中英双语静态 WAV | 自备预编译 PTE |
| `vsi_audio` | ExecuTorch | Dedicated 768 KiB | FVP | VSI 麦克风或 WAV | 自备预编译 PTE |
| `uart_fpga` | ExecuTorch | Dedicated 768 KiB | MPS4 FPGA | 板卡 UART 接收 WAV | 自备预编译 PTE |

### 首次构建和运行

先放置与 `zh_fvp_dedicated` 匹配的 PTE。默认路径见 `show` 的 `model.source_model`。若使用 [中文 ASR 模型发布包](../../resources/asr_zh/README.md) 的 INT8 状态版，解压到仓库根目录，再将下方本地配置示例粘贴到 `asr_zh.local.toml`。

```sh
python mlek.py all asr_zh --variant zh_fvp_dedicated --run
```

这个预设使用 `resources/asr_zh/samples/demo.wav`。运行后从终端查看中文转写。用 `vsi_audio` 配合 `run --audio` 可播放 WAV，宿主设置见 [音频演示](../sections/demos/audio.md)。板卡常驻模式用 `uart_fpga --package`。加载固件后，在 Windows 发送 WAV：

```sh
python mlek.py all asr_zh --variant uart_fpga --package
python mlek.py send asr_zh resources/asr_zh/samples/demo.wav --variant uart_fpga --port COM5
```

把 `COM5` 换成实际串口。用 INT8 发布包配合 `vsi_audio` 或 `uart_fpga` 时，也需要给相应预设配置 PTE 路径和 INT8 状态开关。

### 已有模型和构建环境

首次接入或替换已编译 PTE 后，`compile` 会登记模型契约。契约已经有效时，直接执行后两步。

```sh
python mlek.py compile asr_zh --variant zh_fvp_dedicated
python mlek.py build asr_zh --variant zh_fvp_dedicated
python mlek.py run asr_zh --variant zh_fvp_dedicated
```

INT8 状态版的 `StateQuantization.hpp` 必须与 PTE 同目录。双语版还需匹配的 `TokenBytesBilingual.hpp`。

### 用例参数

默认值以 `zh_fvp_dedicated` 预设为例，其他预设和本机覆盖可用 `show` 查看。
公共 CLI 选项见 [总入口参数表](../../README.md#命令行参数)。表中配置键可用 `--set` 临时覆盖，
也可按下节写入该用例的 `.local.toml`。

| 参数 | 默认值或来源 | 生效阶段 | 可选值与用途 |
| --- | --- | --- | --- |
| `model.source_model` | 默认 768 KiB Dedicated PTE，完整路径见 `show` | 模型契约 | 替换已经编译的 PTE 后执行 `compile` 更新契约。 |
| `build.input_path` | `resources/asr_zh/samples/demo.wav` | 构建 | 静态 WAV 的路径，模型前端使用 16 kHz 音频。 |
| `build.cmake_options.asr_zh_INPUT_MODE` | `STATIC` | 构建 | `STATIC`、`VSI` 或 `UART`。选对应预设可以同时配置运行通道。 |
| `build.cmake_options.asr_zh_INT8_STATE`、`build.cmake_options.asr_zh_BILINGUAL` | 默认关闭，INT8 Shared 和双语预设分别开启对应项 | 构建 | 与 PTE 状态接口一致。启用后提供对应的 `StateQuantization.hpp`，双语还需 `TokenBytesBilingual.hpp`。 |
| `build.cmake_options.asr_zh_TIMING_OUTPUT` | `DETAILED` | 构建 | `AUTO`、`OFF`、`SUMMARY`、`DETAILED`。控制推理计时日志。 |
| `build.cmake_options.asr_zh_VALIDATE` | 静态预设取 CMake 默认值，VSI 和 UART 关闭 | 构建 | 启用对 `demo.wav` 的参考特征和状态对比。改用自定义录音时可设为 `false`。 |
| `run.vsi_port`、`--audio` | `vsi_audio` 预设用 TCP `6010`，默认麦克风 | 运行 | 修改 VSI 服务端口，或用 `--audio` 指定 WAV。 |
| `--port`、`--baud`、`--denoise` | UART 上传选实际串口，通常 `115200`，默认关闭降噪 | 发送 | 板卡使用 `uart_fpga` 预设。Windows 发送时可选 RNNoise 预处理。 |

下面的命令使用已经构建的 `vsi_audio` 固件播放 WAV。

```sh
python mlek.py run asr_zh --variant vsi_audio --audio resources/asr_zh/samples/demo.wav
```

### 本地配置

新建 `configs/usecases/asr_zh.local.toml`，粘贴需要覆盖的项。Git 会忽略这个文件，修改只对下方指定的预设生效。

```toml
[variants.zh_fvp_dedicated.model]
source_model = "resources_downloaded/asr_zh/int8-state-768k/zipformer_small_ctc_zh_u85_1024_dedicated_768k_int8_state.pte"

[variants.zh_fvp_dedicated.build.cmake_options]
asr_zh_INT8_STATE = true
```

这两项用于发布包中的 768 KiB INT8 状态版。只换静态音频时，可在 `[variants.zh_fvp_dedicated.build]` 设置 `input_path`。

```sh
python mlek.py show asr_zh --variant zh_fvp_dedicated
```

`show` 可核对合并后的配置。路径从仓库根目录解析，也可以填写本机绝对路径。

> 下文保留模型与应用说明，以及手工构建或旧脚本的参考步骤。

Current status (2026-11-02): INT8-state Dedicated 768 KiB and corrected standard
Shared_Sram firmware both complete zh1.wav on FPGA. A seven-clip AISHELL boundary
suite completes 38 chunks in FVP; silence, short tails and clip reset pass, but four
clip texts differ from PT2 (including repeated/concatenated variants of the same source).
This is a functional use case with an open backend numerical-accuracy issue.
See the local records under `docs/reports/asr_zh_devrecord/` for the small regression,
full-audio and fixed-feature experiments. This directory is intentionally ignored by Git.

This independent `asr_zh` use case targets ExecuTorch and Ethos-U85-1024.
It processes PCM16 audio incrementally. Static audio, UART uploads and VSI microphone/WAV
input are available; see [the demo guide](../sections/demos/asr_zh.md) for current recording
options. Chinese text is shown in the terminal; the LCD shows English status messages.

The user-audio/FPGA build with ordered hook timing is documented in
`docs/reports/asr_zh_devrecord/asr_zh_zh1_fpga_20261029.md`. For custom audio use `-NoValidation`;
`-NoTensorDump` also disables semihosted tensor dumps in FVP builds. Stage logs now
include Quantize, NPU.Driver, Dequantize and Invoke.Other within each Invoke.Total,
plus preprocessing, decoding and state feedback. The summary includes clip setup
and final text decoding; UART output is outside the measured intervals.

## Model and data contract

The model has 75 inputs and 75 outputs: features at slot 0, 72 layer-cache tensors,
an embedding cache at slot 73, and an INT32 processed-frame counter at slot 74.
Each state output feeds the same input slot on the next chunk. Every new clip resets
the complete state bank and CTC repeat state.

- Features: normalized PCM16 / 32768, 16 kHz, 80-bin Kaldi-compatible log-Fbank.
- Framing: 400 samples / 160-sample shift; Povey window, DC removal, 0.97 preemphasis,
  dither=0, 20–7600 Hz, snip_edges=False with reflected boundaries.
- Model input: FP32 [1,77,80]; advance 64 feature frames (640 ms).
- Output: FP32 [1,16,1000] CTC log probabilities; blank=0.
- Decoder: greedy CTC across chunks, matching byte-BPE lookup and maximal-valid UTF-8
  recovery. The current Chinese display removes ASCII spaces, matching the reference demo.

The current frontend borrows the full PCM clip while computing each real feature frame once.
It retains the 13 overlapping feature frames. It does not yet expose an online PCM
push API. The padded final model chunk follows the existing Python evaluation policy.

## Build

For the Dedicated 768 KiB INT8-state PTE, follow the
[demo model setup](../sections/demos/asr_zh.md#环境与模型). The FP32-state Dedicated
and INT8-state Shared builds require their own compiled models. See the
[Zipformer resource notes](../../resources/asr_zh/README.md) for the model source.
After the Windows ExecuTorch setup, use the following build profiles:

```powershell
# Three fixed reference feature chunks: isolate the NPU/backend from Fbank.
./scripts/windows/build.ps1 -Profile AsrZh -Target FVP -Int8State -FixedFeatures

# Complete static-audio frontend, streaming inference and decoding.
./scripts/windows/build.ps1 -Profile AsrZh -Target FVP -Int8State

# Recommended INT8 state interface; Dedicated 768 KiB.
./scripts/windows/build.ps1 -Profile AsrZh -Target FPGA -Int8State `
  -InputPath 'D:/audio/zh1.wav' -NoValidation -NoTensorDump

# Standard shared SRAM: 3 MiB SRAM temp pool, method/planned pool in DRAM.
./scripts/windows/build.ps1 -Profile AsrZh -Target FPGA -MemoryMode Shared_Sram `
  -ModelPath 'D:/models/zipformer-shared-int8-state.pte' `
  -InputPath 'D:/audio/zh1.wav' -NoValidation -NoTensorDump
```

The static wrapper accepts `-TimingOutput AUTO|OFF|SUMMARY|DETAILED` (default `DETAILED`).
The existing demo commands use `AUTO`, selecting compact UART timing and unprofiled VSI
input without changing their arguments. `OFF` disables ASR profiling; explicit `SUMMARY`
or `DETAILED` requires CPU profiling. Stage totals exclude printing and display.

The wrapper selects Release, Dedicated 768 KiB, an 8 MiB DRAM method pool,
and 1.5 MiB of DRAM temporary memory. FVP uses semihosting; FPGA selects UART retarget.
Shared_Sram instead uses a 3 MiB temp pool at 0x31100000. The NPU scratch is allocated
from that pool, not from an additional SRAM partition. Standard Shared_Sram has
arena_mem_area=cache_mem_area=Axi0 and requires no separate fast scratch. The former
custom DRAM-arena/shared configuration is invalid for this runtime and is obsolete.
The first build compiles the runtime and model array and takes substantially longer
than an incremental build.

By default validation is specific to demo.wav. For another WAV, pass `-InputPath`
and `-NoValidation`. Fixed-feature mode intentionally processes only the three fixture
chunks regardless of the supplied WAV. It must not be used as an audio recognition benchmark.
Use `-AllInputs` with a directory to process multiple WAV files and reset state per clip.

The `all` build skips this model when its target configuration or local PTE is unavailable.
CPU-only and TFLM execution of this PTE are not supported.

## FVP validation

```powershell
.\scripts\windows\run-fvp.ps1 -Profile Firmware -BuildDirectory build/asr_zh/fvp-768k-fixed-int8-state
.\scripts\windows\run-fvp.ps1 -Profile Firmware -BuildDirectory build/asr_zh/fvp-768k-int8-state
```

The Linux/WSL regression commands use a separately built FP32-state model and
expect validation logs from that configuration.

```bash
# Linux/WSL; FVP_PATH can override the default installed model.
timeout -k 5 240 bash scripts/run_asr_zh_fvp.sh > build/asr-zh-fvp-fixed.log 2>&1
/home/mokuroo/.venvs/mlek-asr-et151/bin/python scripts/model_export/asr_zh/check_asr_zh_fvp.py \
  build/asr-zh-fvp-fixed.log build/asr_zh/fvp-768k-fixed --fixed

timeout -k 5 300 bash scripts/run_asr_zh_fvp.sh build/asr_zh/fvp-768k \
  > build/asr-zh-fvp-audio.log 2>&1
/home/mokuroo/.venvs/mlek-asr-et151/bin/python scripts/model_export/asr_zh/check_asr_zh_fvp.py \
  build/asr-zh-fvp-audio.log build/asr_zh/fvp-768k
```

Semihosting must be enabled on the model; the run script supplies the parameter.
An FVP process exit code of zero alone is insufficient: an application can report a
delegate failure and still exit normally. The checker requires successful completion,
checks 74 quantize / 2 NPU / 74 dequantize calls per chunk, and verifies the transcript
in complete-audio mode. It compares all 75 outputs of the first three chunks with the
PT2 reference and writes per-output errors to a JSON report next to the log.

These are functional fast-mode checks, not FPGA timing measurements.
The generated dump files use the FVP build directory as semihosting cwd.
The static runner validates the actual CMake memory mode: Dedicated requires 768 KiB
cache; Shared requires zero separate cache. Its historical default directory
`build/asr_zh/fvp-768k-fixed` currently contains a Shared build; pass an explicit build
directory for a specific baseline. VSI/UART demos use their separate launchers.
Current dumps are named `asr_zh_<clip>_<chunk>_inputs.bin` and `_outputs.bin`, using
three-digit zero-based indices. The first three chunks per clip are dumped; all chunks
emit `ASR_ZH_REGRESSION` frame paths when dumping is enabled. The legacy checker is
for the FP32-state demo; use `scripts/model_export/asr_zh/asr_zh_regression.py` for the
INT8-state boundary suite.
Dumping, validation prints and instrumentation are outside the reported processing
cycle intervals, but may perturb caches; disable validation/dumps for performance work.
On invoke failure, `ASR_ZH_FAILED` identifies the clip/chunk and separate `Failed.*`
stages report the failed attempt. The normal summary contains completed chunks only;
do not read a zero completed-chunk summary as zero work performed before failure.

Model generation uses the same common `validate_pte_model` checks as other PTE use
cases: NPU delegation, accelerator/MAC configuration and memory mode must match the
firmware configuration. No additional model hash gate is introduced. These checks do
not establish numerical equivalence or validate arbitrary custom Vela INI semantics.

## Native tests

```bash
cmake -S tests/processing/asr_zh -B /tmp/mlek-asr-zh-native -G Ninja
cmake --build /tmp/mlek-asr-zh-native -j4
ctest --test-dir /tmp/mlek-asr-zh-native --output-on-failure
```

Address/undefined-behavior sanitizers are enabled on supported native GCC/Clang builds.
Tests cover independent Fbank fixtures including reflected boundaries, exact feature
overlap reuse, tail padding, silence, short clips, CTC blank/repeat behavior across
calls, incomplete/invalid UTF-8 recovery, bounds and all state-buffer feedback.

## Memory placement

Method/planned memory and the separate input buffers live in DRAM. With INT8 states,
the planned+input subtotal is 1,355,696 bytes (706,176 + 649,520); measured method-pool
use including metadata is 1,370,792 bytes. The reserved 8 MiB pool is not the minimum.
The old FP32-state interface used 5,103,796 bytes including metadata.

Dedicated mode needs 1,257,104 bytes of delegate scratch in DRAM and a separate
768 KiB fast SRAM region. Standard shared mode needs 1,769,200 bytes of SRAM scratch
from the 3 MiB temp pool, with no separate fast cache. Validate these against the selected
PTE and its delegate I/O report. Model data is approximately 22 MiB in the read-only
DRAM area. Check the ELF map, temp region and any display/heap/stack allocations before
deployment. The build does not redefine platform-independent library code to call HAL.

## Accuracy and backend findings

The unchanged INT8 PT2 was independently evaluated on a fixed AISHELL-1 test sample:
200 utterances, 20 speakers, 16.57 minutes; FP32 CER 7.9514%, INT8 CER 8.2639%.
This is a sample, not the full test set, and does not establish NPU accuracy.

FVP exposed a defect in the earlier export shortcut: cached TOSA placed the INT32
processed counter first while the newly partitioned delegate passed the INT8 feature
tensor first. Graph/file hashes alone did not capture preprocessing mutations.
The direct-TOSA-cache shortcut is disabled in the export project. A corrected PTE
must pass `scripts/model_export/asr_zh/validate_asr_zh_pte.py`, which compares every runtime delegate
argument with the embedded Vela element width and tensor capacity.

Compilation and validation results for the corrected artifact are recorded alongside
the build logs. Do not deploy the previous PTE with SHA256
9504ceb63703414683732eb5c3355582f4eb9fee344b6e15f23a77835f3be9b8.

## Implementation boundaries

Platform-independent Fbank, state bank and decoder live in `source/lib/mlek/use_case/asr_zh`.
HAL audio, PMU access and the driver profiling wrapper live in the app use case.
The existing English asr handlers, windowing and hard-coded profiler counts are not reused.
The general ExecuTorch build receives operator tracing for asr_zh when CPU profiling is enabled.


Historical checkpoints and backend investigations are archived locally under
`docs/reports/asr_zh_devrecord/`. They describe the configuration at the time of each
experiment; use the current CMake cache to identify an existing build directory.
