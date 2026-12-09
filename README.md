<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# Arm® ML Embedded Evaluation Kit

本项目基于 **Arm® ML Embedded Evaluation Kit (MLEK)** 构建，面向 **Arm® Cortex®-M CPU** 与 **Arm® Ethos™-U NPU**（重点覆盖 **MPS4 / Corstone-320 / Ethos-U85**，并兼容 Corstone-300/310/315），同时支持 **TensorFlow Lite for Microcontrollers (TFLM)** 与 **ExecuTorch** 双框架，提供 **Windows / Linux / WSL** 一致的统一 Python 入口 `mlek.py`，覆盖全部 18 个业务用例的模型编译、固件构建、FVP 仿真与 FPGA 打包部署。

---

## 1. 目录结构速览

```text
ml-embedded-evaluation-kit/
├── mlek.py                         # 统一跨平台 CLI 总入口（Windows / Linux / WSL）
├── configs/
│   ├── machine.example.toml        # 本机工具链与 FVP 路径模板（复制为 machine.local.toml）
│   └── usecases/                   # 18 个业务用例主配置（*.toml）及个人覆盖（*.local.toml）
├── source/
│   ├── app/use_case/               # 17 个底层 C++ 用例固件目录
│   ├── hal/                        # 硬件抽象层（MPS3 / MPS4 / Native）
│   └── lib/                        # 平台无关 ML 公共库与前后处理
├── scripts/
│   ├── py/mlek_cli/                # mlek.py 核心编排实现
│   ├── py/mlek_tools/              # 资源下载、代码生成与校验工具包
│   ├── model_export/               # 模型导出、PT2E 量化、Vela/PTE 编译与契约校验
│   ├── vsi/                        # VSI 摄像头客户端与 Windows 独立摄像头服务入口
│   ├── cmake/                      # CMake 工具链、平台与 Timing Adapter 配置
│   └── windows/                    # 保留的原 Windows PowerShell 基线与串口发送辅助脚本
├── resources/                      # 测试样本、标签与资源清单
└── docs/                           # 统一 CLI 手册、各用例说明、部署与原上游文档
```

---

## 2. 5 分钟快速上手

### 环境前提

- **Python 3.10 – 3.12**（Python 3.10 需先执行 `pip install tomli`；Python 3.11+ 零第三方依赖启动）。
- **至少一套 Arm 交叉工具链**：Linux/WSL 推荐 GNU Arm Toolchain (`arm-none-eabi-gcc`)；Windows 推荐 Arm Toolchain for Embedded (ATFE) 或 Arm Compiler 6 (AC6)。
- **Corstone-320 FVP** 或 **MPS4 FPGA 开发板**（详见 [构建前提](docs/sections/building.md#build-prerequisites) 与 [Windows 构建指南](docs/sections/windows.md)）。

### 3 步跑通第一个用例

```sh
# 第 1 步：拉取仓库与子模块（若已克隆则仅执行 git submodule update）
git clone --recurse-submodules https://github.com/Yoru3103/ml-embedded-evaluation-kit.git
cd ml-embedded-evaluation-kit

# 第 2 步（可选）：若工具链或 FVP 安装在非默认路径，复制并填写本机配置
# 留空或未创建时将自动探测默认路径：
#   Windows 自动扫描 PATH 及所有盘符下的 Program Files/Arm（含 D: 盘）；
#   Linux / WSL 自动扫描 PATH、/usr/local/bin/arm-gnu-toolchain*、/opt 及 ~/FVP_Corstone_SSE-320。
# Linux / WSL:
cp configs/machine.example.toml configs/machine.local.toml
# Windows PowerShell:
# Copy-Item configs/machine.example.toml configs/machine.local.toml

# 第 3 步：一键准备资源、编译并运行 FVP（以图像分类 img_class 为例）
python mlek.py all img_class --run
```

### `mlek.py` 常用命令

| 命令 | 说明 |
| --- | --- |
| `python mlek.py list` | 列出全部 18 个业务用例及所有内置 variant |
| `python mlek.py show <usecase> [--variant <v>]` | 查看合并后的完整生效配置（支持 `--platform windows\|linux\|wsl` 与 `--json`） |
| `python mlek.py setup <usecase> [--variant <v>]` | 准备对应虚拟环境、依赖与默认资源 |
| `python mlek.py compile <usecase> [--variant <v>]` | 执行模型导出 / 量化 / Vela / ExecuTorch 编译并写出模型契约 |
| `python mlek.py build <usecase> [--variant <v>]` | 校验模型契约并执行 CMake 配置与固件编译 |
| `python mlek.py run <usecase> [--variant <v>]` | 启动 FVP 仿真（自动拉起本机 VSI/音频/Semihost 辅助服务）或运行 Native 可执行文件 |
| `python mlek.py package <usecase> [--variant <v>]` | 打包 MPS4 SSE-320 FPGA SD 卡部署包并校验二进制段与 SHA-256 |
| `python mlek.py send <usecase> <文件\|camera> [--variant <v>]` | 向常驻 FVP/FPGA 固件发送图片/音频或接收生成图像 |
| `python mlek.py all <usecase> [--variant <v>] [--run] [--package]` | 串联执行 `setup -> compile -> build`（可选追加 `run` / `package`） |

> 所有执行类命令均支持 `--dry-run` 预览完整计划（不修改磁盘、不调用外部工具），并支持用 `--set section.key=value` 临时覆盖单个参数。

### 三层配置机制

1. **`configs/machine.local.toml`**：个人本机路径（编译器 `bin`、FVP、默认并行数、WSL VSI 地址等），已被 `.gitignore` 忽略。
2. **`configs/usecases/<usecase>.toml`**：受 Git 管理的业务用例主配置，包含基础默认项、平台覆写（`[*.windows]` / `[*.linux]` / `[*.wsl]`）及多套命名预设（`[variants.<name>]`）。
3. **`configs/usecases/<usecase>.local.toml`**：个人临时覆盖（如换测试图片、改模型路径或阈值），已被 `.gitignore` 忽略，不污染仓库状态。

详细说明请阅读 [统一命令行与配置手册](docs/sections/unified_cli.md)。

---

## 3. 跨平台识别与 WSL 摄像头使用入口

`mlek.py` 会自动识别当前运行环境：**原生 Windows** (`windows`)、**原生 Linux** (`linux`) 与 **WSL** (`wsl`，自动继承 `linux` 配置层并叠加 `wsl` 专项配置)，用户无需区分命令格式。

- **环境与工具链隔离**：
  - **Linux / WSL**：共用 `resources_downloaded/env`（以及可选的 `env-onnx2tf`），默认使用 GNU 交叉工具链（`minimind2_small` 使用 ATFE）。
  - **原生 Windows**：自动隔离三套 Python 3.12 环境（`windows-tools/env`、`windows/env`、`windows-executorch/env`）；TFLM 支持 `ac6`/`atfe`（禁用 `gnu`），ExecuTorch 支持 `atfe`/`gnu`（禁用 `ac6`）。
- **模型编译 (`compile`) 平台边界**：
  - **Vela 编译**（如 `coco_detection`、`qrcode/tflm_*`）在 Windows、Linux、WSL 均原生支持。
  - **PT2E 量化、onnx2tf、`asr_zh` 导出**等依赖 Linux/WSL 生态的流程，在 Windows 上执行时会自动阻断并打印可直接复制执行的 WSL 命令。

### WSL + Windows 摄像头 VSI 采集（双端启动）

原生 Windows 和原生 Linux 下，执行 `python mlek.py run <usecase> --variant vsi_camera` 会自动在同机拉起摄像头服务；而在 **WSL** 中由于无法直接访问 Windows 摄像头，需按以下两步分别启动：

```powershell
# 第 1 步（Windows PowerShell）：启动独立摄像头 VSI 服务端
python scripts/vsi/start_windows_camera_server.py --usecase gesture_detection --variant vsi_camera_letterbox --preview
```

```sh
# 第 2 步（WSL 终端）：启动 FVP 仿真并连接 Windows 摄像头服务
python mlek.py run gesture_detection --variant vsi_camera_letterbox
```

- **NAT 网络模式**（默认）：无需填写 `vsi_host`，自动探测 Windows 网关 IP；若端口被拦截，请在 Windows 防火墙放行对应 TCP 端口（默认 `6000`）。
- **Mirrored 网络模式**：在 `configs/machine.local.toml` 的 `[machine.wsl]` 下设置 `vsi_host = "127.0.0.1"`。
- 完整网络、认证密钥（`VSI_VIDEO_AUTHKEY`）与 `crop`/`letterbox` 匹配说明见 [统一 CLI 手册 · WSL 摄像头章节](docs/sections/unified_cli.md#wsl--windows-摄像头-vsi-采集) 与 [VSI 摄像头说明](scripts/vsi/README.md)。

---

## 4. 全部 18 个业务用例入口总表

### 视觉定制用例（5 个）

| 业务用例 | 底层目录 | 框架 | 配置文件 | 详细文档 |
| --- | --- | --- | --- | --- |
| `qrcode` | `qrcode` | TFLM / ExecuTorch | [qrcode.toml](configs/usecases/qrcode.toml) | [QRCode 说明](source/app/use_case/qrcode/README.md) · [Demo 指南](docs/sections/demos/qrcode.md) · [复现与优化](docs/sections/qrcode_reproduction.md) |
| `gesture_detection` | `yolov8_detection` | TFLM / ExecuTorch | [gesture_detection.toml](configs/usecases/gesture_detection.toml) | [手势部署](docs/sections/gesture_all_deployment.md) · [YOLOv8 用例](source/app/use_case/yolov8_detection/README.md) |
| `coco_detection` | `yolov8_detection` | TFLM / ExecuTorch | [coco_detection.toml](configs/usecases/coco_detection.toml) | [COCO 资源说明](resources/coco_detection/README.md) · [YOLOv8 用例](source/app/use_case/yolov8_detection/README.md) |
| `hand_pose` | `yolov8_pose` | TFLM / ExecuTorch | [hand_pose.toml](configs/usecases/hand_pose.toml) | [手部姿态 Demo](docs/sections/demos/hand_pose.md) |
| `pico_face` | `pico_face` | ExecuTorch | [pico_face.toml](configs/usecases/pico_face.toml) | [Pico-Face 说明](docs/use_cases/pico_face.md) |

### 语音定制用例（2 个）

| 业务用例 | 底层目录 | 框架 | 配置文件 | 详细文档 |
| --- | --- | --- | --- | --- |
| `asr_zh` | `asr_zh` | ExecuTorch | [asr_zh.toml](configs/usecases/asr_zh.toml) | [中文流式 ASR 说明](docs/use_cases/asr_zh.md) · [Demo 指南](docs/sections/demos/asr_zh.md) |
| `kws_zh` | `kws_zh` | ExecuTorch | [kws_zh.toml](configs/usecases/kws_zh.toml) | [中文唤醒说明](docs/use_cases/kws_zh.md) · [256KiB 专项](docs/use_cases/kws_zh_dedicated256.md) |

### 端侧 LLM 用例（2 个）

| 业务用例 | 底层目录 | 框架 | 配置文件 | 详细文档 |
| --- | --- | --- | --- | --- |
| `tinystories` | `tinystories` | ExecuTorch | [tinystories.toml](configs/usecases/tinystories.toml) | [TinyStories 说明](source/app/use_case/tinystories/README.md) · [交互演示](source/app/use_case/tinystories/DEMO.md) |
| `minimind2_small` | `minimind2_small` | ExecuTorch | [minimind2_small.toml](configs/usecases/minimind2_small.toml) | [MiniMind2 说明](source/app/use_case/minimind2_small/README.md) |

### 上游标准用例（9 个）

| 业务用例 | 底层目录 | 框架 | 配置文件 | 详细文档 |
| --- | --- | --- | --- | --- |
| `img_class` | `img_class` | TFLM / ExecuTorch | [img_class.toml](configs/usecases/img_class.toml) | [图像分类](docs/use_cases/img_class.md) |
| `asr` | `asr` | TFLM / ExecuTorch | [asr.toml](configs/usecases/asr.toml) | [英文 ASR](docs/use_cases/asr.md) · [Conformer UART 演示](docs/sections/conformer_uart_demo.md) |
| `kws` | `kws` | TFLM | [kws.toml](configs/usecases/kws.toml) | [关键词唤醒](docs/use_cases/kws.md) |
| `kws_asr` | `kws_asr` | TFLM | [kws_asr.toml](configs/usecases/kws_asr.toml) | [KWS + ASR 串联](docs/use_cases/kws_asr.md) |
| `ad` | `ad` | TFLM | [ad.toml](configs/usecases/ad.toml) | [声音异常检测](docs/use_cases/ad.md) |
| `vww` | `vww` | TFLM | [vww.toml](configs/usecases/vww.toml) | [视觉唤醒词](docs/use_cases/visual_wake_word.md) |
| `noise_reduction` | `noise_reduction` | TFLM | [noise_reduction.toml](configs/usecases/noise_reduction.toml) | [RNNoise 降噪](docs/use_cases/noise_reduction.md) |
| `object_detection` | `object_detection` | TFLM | [object_detection.toml](configs/usecases/object_detection.toml) | [YOLO-Fastest 人脸检测](docs/use_cases/object_detection.md) |
| `inference_runner` | `inference_runner` | TFLM | [inference_runner.toml](configs/usecases/inference_runner.toml) | [通用推理执行器](docs/use_cases/inference_runner.md) |

---

## 5. 各核心组件文档导航

- **统一入口与配置体系**
  - [统一命令行 `mlek.py` 完整手册](docs/sections/unified_cli.md)（快速上手、三层配置、跨平台规则、WSL 摄像头、`send` 交互）
- **模型导出、量化与编译**
  - [模型导出框架总览 (`scripts/model_export`)](scripts/model_export/README.md)
  - [YOLOv8 模型导出与量化契约](docs/sections/yolov8_model_export.md)
  - [QRCode 末端反量化](docs/sections/qrcode_output_dequantization.md) · [QRCode 处理优化](docs/sections/qrcode_processing_optimization.md)
  - [手势模型导出与共享 SRAM 部署](docs/sections/gesture_all_deployment.md) · [手势 Shared SRAM 分析](docs/sections/gesture_pte_shared_sse320.md)
- **VSI 视觉 / 音频与板卡交互演示**
  - [Windows / WSL 摄像头 VSI 说明](scripts/vsi/README.md)
  - [FVP 与 FPGA 交互演示总索引](docs/sections/demos/README.md)（含 [实时音频 VSI](docs/sections/demos/audio.md)、[Conformer UART](docs/sections/conformer_uart_demo.md)、[语音降噪实验](docs/sections/asr_denoise_experiment.md)）
- **平台、工具链与硬件部署**
  - [原生 Windows 构建与 FVP 指南](docs/sections/windows.md) · [Windows 构建参数表](docs/sections/windows_build_options.md) · [Windows ExecuTorch](docs/sections/windows_executorch.md) · [Arm DS 工程](docs/sections/windows_armds.md)
  - [构建详解](docs/sections/building.md) · [CMake Presets](docs/sections/cmake_presets.md) · [FVP/FPGA 部署](docs/sections/deployment.md)
  - [内存布局考量](docs/sections/memory_considerations.md) · [Timing Adapters](docs/sections/timing_adapters.md) · [PSRAM 时序配置](docs/sections/psram_timing_configuration.md)
- **测试、性能分析与开发规范**
  - [测试与基准评测](docs/sections/testing_benchmarking.md) · [Wav2Letter 阶段耗时分析](docs/sections/wav2letter_stage_timing.md)
  - [自定义新用例开发](docs/sections/customizing.md) · [代码规范](docs/sections/coding_guidelines.md) · [故障排查](docs/sections/troubleshooting.md) · [FAQ](docs/sections/faq.md)
  - [上游 Arm MLEK 完整英文文档索引](docs/documentation.md)

---

## 6. 平台与框架兼容矩阵

| 目标平台 / 子系统 | NPU | TensorFlow Lite Micro (TFLM) | ExecuTorch |
| --- | --- | --- | --- |
| Arm® Corstone™-320 (MPS4 / FVP) | Ethos™-U85 | ✅ 支持 | ✅ 支持（主力目标） |
| Arm® Corstone™-300 / 310 (MPS3 / FVP) | Ethos™-U55 | ✅ 支持 | ⚠️ 部分支持 |
| Arm® Corstone™-300 / 310 / 315 | Ethos™-U65 | ✅ 支持 | ❌ 暂不支持 |
| Native (Host x86_64 / aarch64) | 无 | ✅ 支持 | ⚠️ 部分支持 |

| 工具链 | TFLM | ExecuTorch | 适用宿主平台 |
| --- | --- | --- | --- |
| Arm Toolchain for Embedded (ATFE / LLVM) | ✅ 支持 | ✅ 支持 | Windows（默认）/ Linux |
| Arm GNU Toolchain (`arm-none-eabi-gcc`) | ✅ 支持（Linux/WSL） | ✅ 支持 | Linux / WSL（默认）、Windows（仅 ExecuTorch） |
| Arm Compiler for Embedded (AC6) | ✅ 支持 | ❌ 不支持 | Windows（仅 TFLM） |

---

## 7. 旧脚本基线兼容说明

当前重构处于验证过渡期，原有 `build_default.py`、`set_up_default_resources.py`、`scripts/windows/*.ps1`、`scripts/**/*.sh` 及 `scripts/export_*.py` 均完整保留，仍可按原有文档作为基线回退或对照使用；待全平台与硬件实测确认无误后再统一清理。
