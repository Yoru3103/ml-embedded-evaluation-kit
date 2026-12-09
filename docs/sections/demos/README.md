# FVP 与 FPGA 交互演示总索引

<!-- SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com> -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

> **推荐统一入口（Windows / Linux / WSL 通用）**：所有演示均已收口至根目录 `mlek.py`，通过 `python mlek.py list <usecase>` 查看预设、`python mlek.py all <usecase> --variant <v> --run` 一键构建并启动 FVP，或用 `python mlek.py package` / `python mlek.py send` 完成 FPGA 打包与文件上传。详见 [统一 CLI 手册](../unified_cli.md)。

| 演示 | 统一 CLI 用例与常用 `--variant` | 原 Windows Profile（旧脚本对照） | 输入与操作指南 |
| --- | --- | --- | --- |
| 图像分类、33 类手势、COCO 检测 | `img_class` / `gesture_detection` / `coco_detection`（`vsi_camera` / `vsi_camera_letterbox`） | `Vision` | [静态图片、VSI 摄像头和 KEY0](../../../scripts/vsi/README.md) |
| 视觉性能测量 | `img_class` / `gesture_detection` / `coco_detection`（`tflm_fvp*` / `pte_fvp*` / `*fpga*`） | `VisionBenchmark` | [单张图片、FVP 时序和 MPS4 打包](../../../scripts/vsi/README.md#fixed-image-timing-benchmark) |
| 中文 KWS、英文 ASR | `kws_zh`（`vsi_audio`）、`asr`（`conformer_vsi_audio`） | `AudioDemo` | [WAV、麦克风和分句参数](audio.md) |
| 中文 ASR | `asr_zh`（`vsi_audio` / `uart_fpga`） | `AudioDemo` | [WAV、麦克风和 FPGA 文件上传](asr_zh.md) |
| 手部关键点 | `hand_pose`（`semihost_fvp` / `uart_fpga`） | `HandPose` | [图片、摄像头和视野设置](hand_pose.md) |
| 二维码与条码检测 | `qrcode`（`semihost_fvp` / `uart_fpga`） | `QrCode` | [换图和摄像头拍摄](qrcode.md) |
| RNNoise 降噪 | `noise_reduction`（`fvp_save_wav`） | `NoiseReduction` | [WAV 与输出文件](../../use_cases/noise_reduction.md) |
| 英文 Conformer 串口演示 | `asr`（`conformer_uart_fvp` / `conformer_uart_fpga`） | `ConformerUart` | [FPGA UART 与 FVP TCP 上传](../conformer_uart_demo.md) |
| Pico Face | `pico_face`（`fvp_dedicated` / `fpga_uart_image`） | `PicoFace` | [模型导出、构建和运行](../../use_cases/pico_face.md) |
| TinyStories | `tinystories`（`demo_fvp` / `demo_fpga`） | `TinyStoriesFvp` / `TinyStories` | [固件和 Raw TCP 交互](../../../source/app/use_case/tinystories/DEMO.md) |
| MiniMind2 Small | `minimind2_small`（`demo_fvp_ctx128` / `demo_fpga_ctx128`） | `MiniMind2Test` | [模型资料、固件和串口交互](../../../source/app/use_case/minimind2_small/README.md) |

## MPS4 FPGA 文件上传

中文 KWS (`kws_zh`)、英文 ASR (`asr`)、中文 ASR (`asr_zh`)、手部关键点 (`hand_pose`) 和二维码 (`qrcode`) 均支持常驻文件接收固件，推荐直接使用统一 CLI：

```sh
# 1. 构建并打包 FPGA 固件（以 asr_zh 为例；其他用例使用各自 uart_fpga / conformer_uart_fpga 预设）
python mlek.py all asr_zh --variant uart_fpga --package

# 2. 烧录 SD 卡复位后，通过串口发送输入文件（把 COM5 替换为实际串口或 /dev/ttyUSB0）
python mlek.py send asr_zh resources/asr_zh/samples/demo.wav --variant uart_fpga --port COM5
```

> 以下保留原 Windows PowerShell (`build.ps1` / `send-fpga-demo-file.ps1`) 旧脚本命令作为过渡期基线对照。首次配置 Windows 环境以及静态图像分类验证见 [Windows 快速入门](../windows.md)。

```powershell
.\scripts\windows\build.ps1 -Framework pte -Action Setup
.\scripts\windows\build.ps1 -Profile FpgaFileDemo -UseCase asr_zh
```

`-UseCase` 可选 `kws_zh`、`asr`、`asr_zh`、`hand-pose`、`qrcode`。
构建输出在 `build/fpga-file/<UseCase>/`。将同一次构建的三份 BIN
（`boot.bin`、`bram.bin`、`ddr.bin`）复制到板卡盘的 `SOFTWARE/`，
将 `bin/sectors/images.txt` 复制到当前 FPGA image 目录。
Revision B 的目录示例为 `MB/HBI0376B/FI101`，以板上的 image 为准。
安全弹出板卡盘并复位，等待固件初始化。有关板卡和加载流程见 [MPS4 部署](../deployment.md#mps3--mps4-fpga-board)。

板卡准备好后，关闭占用 UART0 的串口终端，将 `COM5` 换成实际端口，再发送样例：

```powershell
.\scripts\windows\send-fpga-demo-file.ps1 -UseCase asr_zh `
    -InputPath resources/asr_zh/samples/demo.wav -Port COM5
```

发送脚本使用 115200 波特率，并输出固件返回的结果。加 `-ValidateOnly` 可在连接
板卡前检查和预处理输入。WAV 需要单声道、16 kHz、PCM16，最长 30 秒。
手部输入会转为 224×224 RGB，二维码输入会转为 256×256 灰度图。
若文件发送中途中断，复位板卡后重新发送。
