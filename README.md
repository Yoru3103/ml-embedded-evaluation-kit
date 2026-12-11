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

## 2. 统一入口与快速上手

### 环境前提

- **Python**。Windows 安装 Python 3.12 和 Python Launcher。Linux／WSL 使用 Python 3.10–3.12，其中 Python 3.10 的启动环境需要 `tomli`。
- **Arm 交叉工具链**。Windows 推荐 ATFE，TFLM 也可用 AC6。Linux／WSL 通常使用 GNU Arm Toolchain，并在本机安装 CMake 及 Ninja 或 Make。
- **目标环境**。FVP 仿真需安装 Corstone-320 FVP，FPGA 部署使用 MPS4 开发板。见 [构建前提](docs/sections/building.md#build-prerequisites) 和 [Windows 构建指南](docs/sections/windows.md)。

### 子命令

从仓库根目录运行 `python mlek.py <子命令>`。多数子命令需要指定用例，`list` 可以直接列出
所有用例。选定预设后，构建、运行和交互命令使用同一个 `--variant`。

| 子命令和必填参数 | 用途 |
| --- | --- |
| `list [usecase]` | 列出用例，或查看指定用例的配置路径、默认预设和全部可选预设。 |
| `show <usecase>` | 以 JSON 展示合并配置后的 `machine`、`setup`、`model`、`build`、`run`、`package` 和 `send`。 |
| `setup <usecase>` | 准备对应虚拟环境和依赖。默认资源预设还会获取模型，并按配置准备 NPU 模型。 |
| `compile <usecase>` | 按预设导出、量化或编译模型。预编译预设检查已有模型，并按需要写出模型契约。 |
| `build <usecase>` | 读取所需模型或契约，执行 CMake 配置和固件构建。 |
| `run <usecase>` | 启动已构建的 FVP 或 Native 固件，按预设启动 VSI 或 Semihost 辅助服务。 |
| `package <usecase>` | 为已构建的 FPGA 预设生成 MPS4 SSE-320 SD 卡部署包。 |
| `send <usecase> <target>` | 通过常驻预设支持的通道提交图片、音频或摄像头图像，也可接收 Pico-face 输出。 |
| `all <usecase>` | 执行 `setup → compile → build`，匹配发布模型时跳过 `compile`，可追加 `run` 或 `package`。 |

### 命令行参数

| 参数 | 适用子命令 | 默认值或来源 | 可选值与用途 |
| --- | --- | --- | --- |
| `-h`、`--help` | 总入口及全部子命令 | — | 查看当前入口的参数和说明。 |
| `usecase` | 全部 | `list` 可省略，其余必填 | 用例名，例如 `img_class`、`qrcode`。从 `list` 查看全部名称。 |
| `target` | `send` | 必填 | 输入文件路径，支持摄像头的预设可填 `camera`。Pico-face 取图时填写输出文件名。 |
| `--variant <名称>` | 除 `list` 外的全部 | 用例配置的 `meta.default_variant` | 从 `list <usecase>` 选择。这一项决定框架、内存模式、目标和输入方式的预设组合。 |
| `--platform <宿主>` | 除 `list` 外的全部 | 自动识别当前宿主 | `windows`、`linux`、`wsl`。用于选择宿主配置。预览另一宿主的命令时配合 `--dry-run`，实际执行在对应宿主进行。 |
| `--set section.key=value ...` | 除 `list` 外的全部 | 无覆盖 | 临时覆盖已选预设的配置，可传多个键值。布尔值用 `true` 或 `false`，列表用 JSON 数组。 |
| `--json` | `list`、`show` | `list` 默认文本，`show` 默认 JSON | 输出机器可读的 JSON。`show --json` 与 `show` 的输出相同。 |
| `--dry-run` | `setup`、`compile`、`build`、`run`、`package`、`send`、`all`、`show` | 关闭 | 对执行命令预览动作、路径和参数。`show` 始终只显示配置。 |
| `--jobs <数量>` | `setup`、`compile`、`build`、`all` | 资源准备和固件构建取 `machine.default_jobs`，模板为 `4`。模型编译取导出器默认值 | 正整数。控制默认资源准备和固件构建的并行数。统一模型导出和手部姿态 PT2E 导出也使用显式传入的线程数。 |
| `--headless` | `run`、`all --run` | `run.headless` | 隐藏 FVP LCD 或当前预设支持的预览窗口。 |
| `--fast` | `run`、`all --run` | `run.fast` | 向 FVP 的 Ethos-U 模型传递 fast 选项。固件 Timing Adapter 由 `build.timing_adapter_enabled` 配置。 |
| `--timeout <秒>` | `run`、`all --run` | `run.timeout_seconds` | 非负整数，单位秒。常规模式 `0` 表示不限时，Pico-face 预览在 `0` 时使用 180 秒。 |
| `--image <路径>` | `run`、`all --run` | 使用预设的输入来源 | 向 VSI 视频或 Semihost 辅助服务提供图片。静态样本用例在构建时设置 `build.input_path`。 |
| `--audio <路径>` | `run`、`all --run` | 使用 `run.audio_source` 和预设的输入 | 在 VSI 音频预设中使用 WAV 输入。静态样本用例在构建时设置 `build.input_path`。 |
| `--port <端口>` | `send` | `TCP` | `TCP` 连接 FVP 的 raw UART，`COMx` 在 Windows 连接板卡串口。Semihost 用例使用其预设的文件通道。 |
| `--host <主机[:端口]>` | `send` | `127.0.0.1`，端口取 `run.uart_port` | 为 TCP UART 指定主机和可选端口，例如 `127.0.0.1:5000`。 |
| `--baud <波特率>` | `send` | `send.baud_rate`，通常 `115200` | Windows UART 上传的波特率，须匹配板卡。Pico-face 取图使用接收脚本自身的设置。 |
| `--denoise` | `send` | 关闭 | 在支持的英文 ASR、中文 ASR 和中文 KWS UART 音频上传前执行 RNNoise 降噪。 |
| `--run` | `all` | 关闭 | 构建完成后追加 FVP 或 Native 运行。 |
| `--package` | `all` | 关闭 | 构建完成后为 FPGA 预设追加 SD 卡打包。 |

可用 `--set` 临时替换样本、指定并行度并预览构建命令。去掉 `--dry-run` 后即可执行。

```sh
python mlek.py build img_class --variant tflm_fvp --jobs 8 --set build.input_path=resources/img_class/samples/dog.bmp --dry-run
```

### 首次克隆

```sh
git clone --branch refactor/unified-cli --recurse-submodules https://github.com/Yoru3103/ml-embedded-evaluation-kit.git
cd ml-embedded-evaluation-kit
```

用例模型按选定预设由 `setup` 下载，发布资源集中存放在独立的 [MLEK 模型仓库](https://github.com/Yoru3103/mlek-models)。

### 本机工具链与 FVP 配置

`mlek.py` 会自动查找已经安装的交叉编译器和 FVP。需要手动指定路径或固定所用版本时，编辑
`configs/machine.local.toml`，仅填写要覆盖的字段。该文件已被 Git 忽略。`atfe_bin` 和
`gnu_bin` 指向编译器的 `bin` 目录，`fvp_path` 指向 FVP 可执行文件。以下路径为示例。

```toml
[machine]
default_jobs = 8

[machine.windows]
atfe_bin = "D:/Program Files/Arm/Development Studio 2026.0-1/sw/atfe-pro22.1.0/bin"
fvp_path = "D:/Program Files/Arm/FVP_Corstone_SSE-320/models/Win64_VC2019/FVP_Corstone_SSE-320.exe"

[machine.linux]
gnu_bin = "/opt/arm-gnu-toolchain/bin"
fvp_path = "/opt/FVP_Corstone_SSE-320/models/Linux64_GCC-9.3/FVP_Corstone_SSE-320"
```

只需填写你使用的宿主。WSL 继承 `[machine.linux]`，有不同的路径时可用 `[machine.wsl]`
覆盖。Windows 可以用正斜杠填写路径。其他字段见 [本机配置模板](configs/machine.example.toml)。
在下面的 `build` 和 `run` 命令后加 `--dry-run`，可分别预览构建命令和 FVP 路径。

### 单独准备环境和分步运行

**环境准备的入口是 `mlek.py setup <用例> --variant <预设>`。** 它会创建或复用仓库内的
Python 虚拟环境。已安装的包满足版本要求时直接复用，切换用例时按当前预设补齐依赖和默认资源。
Windows 上 CMake 和 Ninja 由独立的 `resources_downloaded/windows-tools/env` 管理，TFLM
和 ExecuTorch 使用各自的模型环境。构建和运行会自动使用对应环境。

对 `img_class` 这类默认资源预设，原有的 `set_up_default_resources.py` 由 `setup` 在内部
调用，负责下载默认资源并按预设准备 NPU 模型。自备模型所需的权重、PTE 和标签按
[对应模块指南](#4-全部-18-个业务用例入口总表) 放置。

Windows PowerShell 使用以下命令。第一条只执行环境和资源准备阶段。

```powershell
py -3.12 .\mlek.py setup img_class --variant tflm_fvp
py -3.12 .\mlek.py build img_class --variant tflm_fvp
py -3.12 .\mlek.py run img_class --variant tflm_fvp
```

Linux／WSL 使用以下命令。

```sh
python3 mlek.py setup img_class --variant tflm_fvp
python3 mlek.py build img_class --variant tflm_fvp
python3 mlek.py run img_class --variant tflm_fvp
```

启动 FVP 后，可在终端查看分类结果。环境和模型已经就绪时，改源码后直接执行 `build`，
已有固件时直接执行 `run`。换到需要其他环境或默认资源的预设时，为该预设执行 `setup`。
需要导出模型或登记已有模型契约的预设，按模块说明在 `setup` 和 `build` 之间执行 `compile`。

### 一键执行

希望依次完成环境准备、模型阶段、构建和 FVP 运行时，使用 `all --run`。

```powershell
py -3.12 .\mlek.py all img_class --variant tflm_fvp --run
```

Linux／WSL 使用 `python3 mlek.py all img_class --variant tflm_fvp --run`。

### 三层配置与参数修改指引

1. **`configs/machine.local.toml`**（可选，Git 已忽略）：存放本机工具链、FVP、默认并行数、WSL 摄像头 IP 等机器级设置。**默认安装路径可不建此文件**，仅非默认路径时从 `configs/machine.example.toml` 复制一份填写。
2. **`configs/usecases/<usecase>.toml`**（受 Git 管理）：每个业务用例的主配置。文件按**从常用到进阶**排布，打开任意一份 `.toml` 后直接看最上方即可：
   - **文件顶部注释速查卡**：直接列出该用例最常改的 3–5 个字段与常用命令。
   - **`[model]` 最前方**：`source_model`（源权重或预编译模型路径）、`calibration_dir` / `validation_dir` / `image_size` 等模型输入。
   - **`[build]` 最前方**：`model_path`（直接指定固件模型。`build.from_contract=true` 的预设以契约里的模型为准）、`input_path`（测试图片/音频路径）、`labels_path`、输入尺寸与 `resize_mode`。
   - **分隔注释线以下**：平台、工具链、NPU 硬件参数（通常随 `--variant` 自动切换，无需手动修改）。
   - **文件下半部分 `[variants.<名称>]`**：该用例全部可用的 `--variant` 预设定义。
3. **`configs/usecases/<usecase>.local.toml`**（可选，Git 已忽略）：**不需要整份复制粘贴！** 不建也能直接运行；只有当你想长期修改某些参数（如换模型/测试图）又不想污染 Git 时，手动新建同名 `.local.toml`，**只写需要修改的那几行**即可：

```toml
# 示例：configs/usecases/coco_detection.local.toml（只写要改的几行，不必复制主文件）
[model]
source_model = "resources_downloaded/coco_detection/source/best_int8.tflite"

[build]
input_path = "resources/coco_detection/samples/000000058350.jpg"
```

临时试跑一次可直接用 `--set`，连 `.local.toml` 都不用建：

```sh
python mlek.py build img_class --variant tflm_fvp --set build.input_path=resources/img_class/samples/dog.bmp
```

**如何查参数 & 想改什么去哪改：**

- 查某用例有哪些 `--variant`：`python mlek.py list <usecase>`（或查看 `configs/usecases/<usecase>.toml` 下半部分 `[variants.*]`）。
- 查看当前用例和预设的生效配置，执行 `python mlek.py show <usecase> --variant <v>`。

| 你想修改的内容 | 修改位置（及 TOML 内对应节） | 常见字段示例 |
| --- | --- | --- |
| 切换框架 / FVP 或 FPGA / 内存模式 / 摄像头或静态输入 | 命令行传 `--variant <名称>` | `--variant pte_fpga_dedicated`、`--variant vsi_camera` |
| 本机工具链 / FVP 路径 / 默认编译线程数 / WSL VSI IP | `configs/machine.local.toml`（`[machine]` / `[machine.windows]` / `[machine.wsl]`） | `atfe_bin`、`fvp_path`、`default_jobs`、`vsi_host` |
| 源权重（`.pt`/`.onnx`/`.tflite`）、校准集、量化/反量化参数 | `<usecase>.toml` 顶部 **`[model]`**（建议写入 `.local.toml` 或 `--set`） | `source_model`、`calibration_dir`、`validation_dir`、`preprocessing`、`output_type` |
| 固件模型、测试图片/音频、标签文件、输入尺寸、类别数 | `<usecase>.toml` 顶部 **`[build]`**（建议写入 `.local.toml` 或 `--set`） | `model_path`、`input_path`、`labels_path`、`image_size` / `image_width` / `image_height`、`num_classes`、`resize_mode` |
| 激活池大小、Timing Adapter、PMU 分组 | `<usecase>.toml` **`[build]`** 进阶段（写入 `.local.toml` 或 `--set`） | `activation_buf_sz`、`ta_config_file`、`pmu_group`、`cache_size_kib` |
| 用例专属 CMake 开关（置信度/NMS 阈值、OBB、输入模式等） | `<usecase>.toml` **`[build.cmake_options]`**（写入 `.local.toml` 或 `--set`） | `<usecase>_SCORE_THRESHOLD`、`<usecase>_INPUT_MODE` 等 |
| FVP 超时、无头模式、fast 模式、VSI/UART 端口 | `<usecase>.toml` **`[run]`** 或 CLI 参数 | `vsi_port`、`vsi_resize_mode`、`uart_port`、`headless`、`fast`（或直接 `--headless`、`--fast`、`--timeout`） |
| FPGA 打包目录 | `<usecase>.toml` 的 `[package]`，或 `--set` | `package.output_dir`，默认 `build/packages/<用例>/<预设>` |

各用例的参数、预设默认值和可复制的本地覆盖示例见 [用例入口总表](#4-全部-18-个业务用例入口总表)。
更多示例（含 `.local.toml` 局部覆写写法）请阅读 [统一命令行与配置手册](docs/sections/unified_cli.md)。

---

## 3. 跨平台识别与 WSL 摄像头使用入口

`mlek.py` 会自动识别当前运行环境：**原生 Windows** (`windows`)、**原生 Linux** (`linux`) 与 **WSL** (`wsl`，自动继承 `linux` 配置层并叠加 `wsl` 专项配置)，用户无需区分命令格式。

- **环境与工具链隔离**：
  - **Linux / WSL**：共用 `resources_downloaded/env`（以及可选的 `env-onnx2tf`），默认使用 GNU 交叉工具链（`minimind2_small` 使用 ATFE）。
  - **原生 Windows**：自动隔离三套 Python 3.12 环境（`windows-tools/env`、`windows/env`、`windows-executorch/env`）；TFLM 支持 `ac6`/`atfe`（禁用 `gnu`），ExecuTorch 支持 `atfe`/`gnu`（禁用 `ac6`）。
### 模型编译与固件构建的宿主选择

| 模型阶段 | 原生 Windows | Linux／WSL |
| --- | --- | --- |
| 已有 `.pte` 或已编译 `.tflite` | 直接使用模型，需契约的预设可用 `model.mode=external` 登记 | 同样支持 |
| 对量化 `.tflite` 执行 Vela，例如 `coco_detection/tflm_fvp_dedicated`、`qrcode/tflm_fvp_dedicated` | 支持 | 支持 |
| QR Code 权重导出和 QOperator ONNX 路线、手部姿态 PT2E、手势 `fastcache_384k`、中文 ASR 重新导出 | 使用 Linux／WSL 生成的模型与契约，再构建 Windows 固件 | 支持相应导出预设 |
| `img_class/et_fvp` 默认 ExecuTorch PTE 准备 | 使用兼容的预编译 PTE，路径见 `show` | 可通过 `setup` 准备模型 |

二维码默认预设 `pte_fvp_dedicated` 在 `setup` 时下载预编译 PTE，可直接执行 `build` 或使用 `all`。
修改 NPU 或内存配置时，可从发布的量化 PT2 或 INT8 TFLite 重新编译。详见 [二维码用例说明](source/app/use_case/qrcode/README.md#从量化模型重新编译)。

Windows 对 Linux／WSL 专用编译运行 `compile` 时会给出 WSL 命令。用 `all` 时，入口在安装依赖前
提示交接流程。WSL 与 Windows 使用同一份检出时，共用 `build/models`。使用两份检出时，在 WSL 的
`configs/machine.local.toml` 中为 `[machine.wsl]` 设置 `model_output_root`，指向 Windows 检出的
`build/models` 挂载路径。WSL 导出完成后，Windows 用同一预设执行 `setup`、`build`、`run`。
路径和命令示例见 [统一 CLI 手册](docs/sections/unified_cli.md#wsl-编译模型windows-构建固件)。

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
