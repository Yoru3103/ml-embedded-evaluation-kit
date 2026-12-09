<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
<open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->
# 手部关键点 FVP 按键拍摄演示

PC 摄像头预览 → 中心正方形裁剪 → 224×224 RGB → 空格拍摄 → semihosting →
SSE-320 FVP / U85 模型推理 → LCD 输入图像、手部框、21 个关键点及 20 条骨架连线。
只绘制超过置信度阈值的关键点；一条连线的两个端点都达到阈值才显示。
LCD 保持本次结果，直到下一次拍摄开始处理。终端同时打印手部框及关键点坐标。

## 统一 CLI 使用指南

从仓库根目录执行命令。环境与工具路径见 [统一 CLI 手册](../unified_cli.md)，预设来自 [`hand_pose.toml`](../../../configs/usecases/hand_pose.toml)。

### 预设与功能

| 预设 | 框架 | 内存模式 | 目标 | 输入或功能 | 模型来源 |
| --- | --- | --- | --- | --- | --- |
| `pte_fvp_dedicated`（默认） | ExecuTorch | Dedicated 256 KiB | FVP | 静态图，split 四输出 | 自备权重 → PT2E PTE |
| `pte_fpga_dedicated` | ExecuTorch | Dedicated 256 KiB | MPS4 FPGA | 静态图，split 四输出 | 自备权重 → PT2E PTE |
| `tflm_fvp_dedicated` | TFLM | Dedicated 256 KiB | FVP | 静态图，packed 输出 | 自备预编译 TFLite |
| `semihost_fvp` | ExecuTorch | Dedicated 256 KiB | FVP | 常驻，接收文件或摄像头画面 | 自备预编译 PTE |
| `uart_fpga` | ExecuTorch | Dedicated 256 KiB | MPS4 FPGA | 板卡 UART 接收图片 | 自备预编译 PTE |

### 首次构建和运行

已有 `hand_pose_u85-1024_ded_256KiB_mixed.pte` 时，按 `show` 的 `model.source_model` 放在指定位置。该 PTE 接收 224 × 224 RGB，使用 split 四输出和 Dedicated 256 KiB cache。先启动 FVP，看到常驻程序等待输入后，再在第二个终端发送图片。

```sh
python mlek.py all hand_pose --variant semihost_fvp --run
```

第二个终端发送测试图。

```sh
python mlek.py send hand_pose resources/yolov8_pose/samples/test03.jpg --variant semihost_fvp
```

检查 LCD 上的关键点和连线。摄像头输入可将 `send` 的图片路径改为 `camera`。如果从权重导出静态图 PTE，先在 Linux／WSL 按 [模型导出说明](../unified_cli.md#windowslinux-和-wsl) 准备权重、校准清单、Vela INI 和 `pt2pte-toolchain`，再执行 `python mlek.py all hand_pose --variant pte_fvp_dedicated --run`。

### 已有模型和构建环境

首次使用或换了预编译 PTE 后，对 `semihost_fvp` 执行一次 `compile` 登记契约。后续只改固件时执行：

```sh
python mlek.py build hand_pose --variant semihost_fvp
python mlek.py run hand_pose --variant semihost_fvp
```

板卡常驻模式用 `python mlek.py all hand_pose --variant uart_fpga --package`。加载固件后，在 Windows 把 `COM5` 换成实际串口。

```sh
python mlek.py send hand_pose resources/yolov8_pose/samples/test03.jpg --variant uart_fpga --port COM5
```

### 用例参数

默认值以 `pte_fvp_dedicated` 预设为例，其他预设和本机覆盖可用 `show` 查看。
公共 CLI 选项见 [总入口参数表](../../../README.md#命令行参数)。表中配置键可用 `--set` 临时覆盖，
也可按下节写入该用例的 `.local.toml`。

| 参数 | 默认值或来源 | 生效阶段 | 可选值与用途 |
| --- | --- | --- | --- |
| `model.source_model`、`model.calibration_list` | `resources_downloaded/yolov8_pose/best.pt`、同目录的 `train_seed42_500.txt` | 模型编译 | PT2E 使用的权重和校准图片列表。`semihost_fvp` 等外部预设的 `source_model` 指向预编译模型。 |
| `model.vela_config`、`model.pt2pte_path` | `resources_downloaded/yolov8_pose/vela.ini`，工具源码路径可选 | 模型编译 | 提供包含目标 system config 的 INI。用 `pt2pte_path` 指定可导入 `pt2pte` 的工具源码目录。 |
| `build.input_path`、`build.image_size`、`build.labels_path` | `resources/yolov8_pose/samples/test03.jpg`、`224` 像素、`hand_pose.yaml` | 构建 | 静态样本、模型输入边长和类别标签。常驻模式用 `send` 更换输入。 |
| `build.cmake_options.yolov8_pose_INPUT_MODE` | `STATIC` | 构建 | `STATIC`、`SEMIHOST` 或 `UART`。优先使用对应预设。 |
| `build.cmake_options.yolov8_pose_OUTPUT_TOPOLOGY`、`build.cmake_options.yolov8_pose_COORDINATES_NORMALIZED` | PTE 为 `SPLIT`、`false`，TFLM 为 `PACKED`、`true` | 构建 | 输出布局可选 `AUTO`、`PACKED`、`SPLIT`，坐标类型按实际模型设置。 |
| `build.cmake_options.yolov8_pose_MAX_DETECTIONS`、`build.cmake_options.yolov8_pose_KEYPOINT_THRESHOLD` | `2`、`0.25`（关键点阈值取 CMake 默认值） | 构建 | NMS 后保留的实例数和显示关键点的最低置信度。 |
| `--image`、`--port` | Semihost 默认等待输入，板卡串口需指定 | 运行、发送 | FVP 可用 `run --image` 或 `send` 送图。板卡使用 `uart_fpga` 和 Windows COM 端口。 |

以下例子使用已经导出了模型并生成契约的静态图预设。

```sh
python mlek.py build hand_pose --variant pte_fvp_dedicated --set build.cmake_options.yolov8_pose_KEYPOINT_THRESHOLD=0.3
```

### 本地配置

新建 `configs/usecases/hand_pose.local.toml`，粘贴需要覆盖的项。Git 会忽略这个文件，修改只对下方指定的预设生效。

```toml
[variants.semihost_fvp.model]
source_model = "resources_downloaded/yolov8_pose/hand_pose_u85-1024_ded_256KiB_mixed.pte"
```

这里可填预编译 PTE 的绝对路径。换 PTE 后，执行 `python mlek.py compile hand_pose --variant semihost_fvp` 更新契约。

```sh
python mlek.py show hand_pose --variant semihost_fvp
```

`show` 可核对合并后的配置。路径从仓库根目录解析，也可以填写本机绝对路径。

> 下文保留模型与应用说明，以及手工构建或旧脚本的参考步骤。

## 旧脚本启动参考（Windows PowerShell）

按 [Windows 指南](../windows.md) 准备工具。从仓库根目录启动 PowerShell，
先安装 ExecuTorch 构建环境，再构建：

```powershell
.\scripts\windows\build.ps1 -Framework pte -Action Setup
.\scripts\windows\build.ps1 -Profile HandPose
```

需另行提供与以下接口匹配的 PTE。运行构建命令时，可用 `-ModelPath` 指定文件，
也可放到默认路径：
`resources_downloaded/yolov8_pose/hand_pose_u85-1024_ded_256KiB_mixed.pte`，
输入 224 × 224 RGB，split 四输出、像素坐标，U85 1024 MAC、Dedicated SRAM 256 KiB。
默认 LCD 按 1:1 显示 224 × 224 模型输入，便于观察手部关键点及连线。
构建目录为 `build/fvp-hand-pose/dedicated-256k`。

同一 PTE 的 FPGA 静态图片固件使用：

```powershell
.\scripts\windows\build.ps1 -Profile HandPose -Target FPGA
```

产物为 `build/fpga-hand-pose/dedicated-256k/bin/mlek_yolov8_pose.axf`。

启动摄像头模式（默认；也可显式加 `-Camera`）：

```powershell
.\scripts\windows\run-fvp.ps1 -Profile HandPose
```

点击摄像头预览窗口使其获得焦点：

- **空格**：拍摄当前帧并识别。
- 推理期间继续预览，忽略新的拍摄，不积压帧。
- 提示 `Detections: ... | SPACE: capture again` 后可再次拍摄。
- **Q / Esc / 关闭预览窗口**：退出，清理摄像头和该次启动的 FVP。
- 原终端的 **Ctrl+C / Q** 也可退出。

启动时不自动拍摄，不重放旧请求。预览操作提示不进入模型输入。
默认从摄像头原生画面截取中心正方形，再缩放至模型输入；预览显示这张 224×224
448×448 的可调显示窗口（输入尺寸的 2 倍），操作提示放在图像外的黑条中。
空格提交的像素与当时预览一致。请把完整手部放在方形取景范围内。
预览标注 LIVE 并持续刷新，LCD 保持最近一次拍摄结果；比较定位时请使用
`hand-pose-input-preview.png`，避免拿不同时间的手势直接比较。
同一构建目录只运行一个实例。相机编号或后端可调整：

```powershell
.\scripts\windows\run-fvp.ps1 -Profile HandPose -CameraIndex 1 -CameraBackend msmf
```

保留完整摄像头视野、恢复此前等比例补边方式：

```powershell
.\scripts\windows\run-fvp.ps1 -Profile HandPose -Framing letterbox
```

此时预览仍显示模型实际接收的 224×224 图像及补边，而不是原始宽幅画面。

摄像头模式使用带 GUI 的 OpenCV，安装到启动脚本所用的 Python 环境：

```powershell
.\resources_downloaded\windows-executorch\env\Scripts\python.exe -m pip install -r scripts/windows/requirements-qrcode-camera.txt
```

## 文件输入与排查

不用摄像头，也可运行一张图片；正常模式会保持结果：

```powershell
.\scripts\windows\run-fvp.ps1 -Profile HandPose -ImagePath resources/yolov8_pose/samples/test03.jpg
```

另一个终端可以向同一实例发送下一张图：

```powershell
.\scripts\windows\send-hand-pose-image.ps1 -ImagePath "D:\demo\hand.jpg"
```

无界面轻量检查（输出 `HAND_POSE_RESULT` 后退出）：

```powershell
.\scripts\windows\run-fvp.ps1 -Profile HandPose `
    -ImagePath resources/yolov8_pose/samples/test03.jpg -Headless -SmokeTimeoutSeconds 180
```

构建目录中 `hand-pose-input-preview.png` 是实际提交给模型的 RGB 图像，
`hand-pose-fvp.log` / `hand-pose-fvp.err.log` 是 FVP 日志，
`hand-pose-camera.log` / `hand-pose-camera.err.log` 是摄像头日志。
自定义构建目录时，所有命令使用相同的 `-BuildDirectory`。

输入采用独立的 `HPD1` 请求格式，带 ID、尺寸、RGB 字节数和 CRC32，避免与二维码
灰度输入混用。预处理保持比例，默认裁剪、可选灰色补边；LCD 绘制模型输入对应的图像，
所以点与线不需要再换算回原始摄像头分辨率。
复用已有手部后处理及摄像头监督脚本；实现位于应用层与外围脚本，没有修改 HAL。
这里使用 FVP functional fast 模式，计时不能当成真实硬件性能。

轻量验收：8 项 Python 测试、灰度/RGB 请求解析 C++ 测试及选定文件静态检查通过。
FVP 无界面运行 `test03.jpg` 检测到 1 只手并打印全部 21 个关键点。
摄像头按键交互以模拟帧验证，完整 LCD / 预览窗口效果尚未人工验收。
