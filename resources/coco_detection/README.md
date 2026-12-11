# COCO detector imported from the alif project

## 统一 CLI 使用指南

从仓库根目录执行命令。环境与工具路径见 [统一 CLI 手册](../../docs/sections/unified_cli.md)，预设来自 [`coco_detection.toml`](../../configs/usecases/coco_detection.toml)。

### 预设与功能

| 预设 | 框架 | 内存模式 | 目标 | 输入或功能 | 模型来源 |
| --- | --- | --- | --- | --- | --- |
| `tflm_fvp_dedicated`（默认） | TFLM | Dedicated 384 KiB | FVP | 80 类静态图片 | `setup` 下载量化和预编译 TFLite |
| `tflm_fpga_dedicated` | TFLM | Dedicated 384 KiB | MPS4 FPGA | 80 类静态图片 | 自备量化 TFLite → Vela TFLite |
| `vsi_camera` | TFLM | Dedicated 384 KiB | FVP | VSI 摄像头，KEY0 拍摄 | 自备量化 TFLite → Vela TFLite |
| `vsi_camera_fast` | TFLM | Dedicated 384 KiB | FVP | VSI 摄像头，连续采集 | 自备量化 TFLite → Vela TFLite |
| `pte_fvp_dedicated` | ExecuTorch | Dedicated 384 KiB | FVP | 80 类静态图片 | 自备预编译 PTE |

### 首次构建和运行

默认预设运行 `python mlek.py setup coco_detection` 后，直接执行 `python mlek.py build coco_detection`。
量化模型安装到 `resources_downloaded/coco_detection/quantized/coco_256x256_int8.tflite`，可用于重新编译。
其他 TFLM 预设可从 `show` 查看其量化模型路径。

```sh
python mlek.py all coco_detection --variant tflm_fvp_dedicated --run
```

LCD 会展示仓库自带的参考图和检测框。摄像头改用 `vsi_camera`，按 KEY0 拍摄。WSL 搭配 Windows 摄像头时，先按 [VSI 指南](../../scripts/vsi/README.md) 启动服务。FPGA 打包使用 `python mlek.py all coco_detection --variant tflm_fpga_dedicated --package`。

### 已有模型和构建环境

TFLM 预设保留对应编译目录里的 Vela 模型和 `compile_contract.json`。这两个文件就绪后，可直接重建。

```sh
python mlek.py build coco_detection --variant tflm_fvp_dedicated
python mlek.py run coco_detection --variant tflm_fvp_dedicated
```

已有 COCO PTE 时选 `pte_fvp_dedicated`，按 `show` 的 `model.source_model` 放入对应 PTE。首次执行该预设的 `compile` 会登记契约。

### 用例参数

默认值以 `tflm_fvp_dedicated` 预设为例，其他预设和本机覆盖可用 `show` 查看。
公共 CLI 选项见 [总入口参数表](../../README.md#命令行参数)。表中配置键可用 `--set` 临时覆盖，
也可按下节写入该用例的 `.local.toml`。

| 参数 | 默认值或来源 | 生效阶段 | 可选值与用途 |
| --- | --- | --- | --- |
| `model.source_model` | `resources_downloaded/coco_detection/quantized/coco_256x256_int8.tflite` | 模型编译 | 默认 `setup` 下载量化模型，显式运行 `compile` 时 Vela 使用该文件。 |
| `build.input_path`、`build.image_size` | `resources/coco_detection/samples/000000058350.jpg`、`256` 像素 | 构建 | 静态样本路径和模型输入边长。只换测试图片时保留模型尺寸。 |
| `build.labels_path`、`build.num_classes` | `resources/coco_detection/coco128.yaml`、`80` | 构建 | 供固件使用的标签文件和类别数。 |
| `build.resize_mode`、`run.vsi_resize_mode` | TFLM 为 `crop`。PTE 静态预设为 `letterbox` | 构建、运行 | 前者用于静态图，后者用于 VSI 图像。可选 `crop` 或 `letterbox`，应与模型校准方式一致。 |
| `build.cmake_options.yolov8_detection_SCORE_THRESHOLD`、`build.cmake_options.yolov8_detection_NMS_THRESHOLD`、`build.cmake_options.yolov8_detection_MAX_DETECTIONS` | `0.1`、`0.45`、`20` | 构建 | 置信度、NMS IoU 和检测框上限。 |
| `build.cmake_options.yolov8_detection_BOX_COORDINATES`、`build.cmake_options.yolov8_detection_DISPLAY_DOWNSCALE` | `normalized`、`2` | 构建 | 解码可以选择 `auto`、`normalized`、`pixels`，默认模型用归一化坐标。LCD 缩放是整数倍数。 |
| `run.vsi_port`、`--image` | 视频端口模板 `6000`，默认摄像头 | 运行 | 用于 `vsi_camera` 和 `vsi_camera_fast`。前者等 KEY0，后者连续取帧。 |

模型和契约已准备好时，可直接重建以试验检测阈值。

```sh
python mlek.py build coco_detection --variant tflm_fvp_dedicated --set build.cmake_options.yolov8_detection_SCORE_THRESHOLD=0.15
```

### 本地配置

新建 `configs/usecases/coco_detection.local.toml`，粘贴需要覆盖的项。Git 会忽略这个文件，修改只对下方指定的预设生效。

```toml
[variants.tflm_fvp_dedicated.model]
source_model = "resources_downloaded/coco_detection/source/best_int8.tflite"

[variants.tflm_fvp_dedicated.build]
input_path = "resources/coco_detection/samples/000000058350.jpg"
```

更换量化源模型后重新执行 `compile`。只换测试图片时直接执行 `build`。预设输入为 256 × 256，其他尺寸需要同尺寸模型及对应固件配置。

```sh
python mlek.py show coco_detection --variant tflm_fvp_dedicated
```

`show` 可核对合并后的配置。路径从仓库根目录解析，也可以填写本机绝对路径。

> 下文保留模型与应用说明，以及手工构建或旧脚本的参考步骤。

This profile ports the alif `best_int8` default from
`scripts/build_yolov8_fvp320.sh`, rather than the optional 640-pixel YOLOv8n model.
It reuses MLEK's `yolov8_detection` application, camera HAL, class-aware NMS and LCD
box drawing. The existing image-classification and gesture firmware are retained
in their original build directory.

The imported resources are the original `coco128.yaml` label mapping and
`20260827_Model/000000058350.jpg` reference image. The YAML retains its original
Ultralytics attribution. The image is the corresponding COCO reference sample.
Only the YAML's 80 class names are used by firmware generation.

The original model is copied to
`resources_downloaded/coco_detection/source/best_int8.tflite` and has SHA256
`f1f1f92cd1fa6f6e33c040c17006037456cf7844936d7b772890954f7f4b1f26`.
The default unified CLI downloads this quantized model from the independent model
repository. The legacy build script uses its original path and can import the model
using `COCO_MODEL_SOURCE` or `ALIF_ROOT`.

| Setting | Value |
| --- | --- |
| Input | float32 RGB NCHW `[1,3,256,256]`, pixels divided by 255 |
| Output | float32 `[1,84,1344]`: normalized XYWH plus 80 class probabilities |
| Confidence / NMS thresholds | 0.1 / 0.45, matching the alif build script |
| Maximum detections | 20 |
| LCD downscale | 2, preserving image aspect ratio |
| TFLM arena | 2 MiB, matching the alif default |
| Current NPU profile | U85-1024, Dedicated_Sram, 384 KiB fast cache |

The original alif default uses U85-256 with Shared_Sram. This port recompiles the
same source graph with the current MLEK Vela configuration for U85-1024 and
Dedicated_Sram. Vela logs and hashes are saved in `build-coco-vsi`.
The compiled graph has a 1397760-byte scratch tensor. TFLM reuses storage across
tensor lifetimes: startup measured 1398352 arena bytes, so the original 2 MiB
reservation is sufficient. This arena metric does not include the separate
384 KiB NPU fast cache, frame buffer, heap or stack.

The profile explicitly sets `yolov8_detection_BOX_COORDINATES=normalized`, as
alif's decoder does. The reference image produces some coordinates above 2.0;
automatic magnitude-based inference would incorrectly interpret this output as
pixels. Other YOLO profiles retain the existing `auto` default.

Build from the MLEK root:

```bash
bash scripts/vsi/build_coco_fvp320.sh
```

Start the existing Windows camera preview server, then run:

```bash
VSI_VIDEO_HOST=<Windows-host-IP> bash scripts/vsi/run_coco_fvp320.sh
```

For WSL mirrored networking, use `VSI_VIDEO_HOST=127.0.0.1`. If unset, the run
script uses the default IPv4 gateway, as appropriate for ordinary WSL NAT.
The FVP board panel and LCD are enabled. Press KEY0 to capture one 256x256 RGB
frame, run detection and show boxes, class names and scores. The display remains
unchanged until the next fresh KEY0 press; holding the button does not repeat.
The Windows lower preview shows the same transmitted frame before annotations.

Validation on 2026-11-06 used the same RGB bytes for the original model's LiteRT
CPU execution and the compiled model on Corstone-320 FVP. The highest detection
was class 53 (`pizza`) in both, with matching XYWH geometry. Confidence was
0.554081 on CPU and 0.529271 on FVP; these values are not numerically identical.
FVP returned four detections: pizza, two people and a couch. This is a reference
image check, not an accuracy evaluation over the COCO dataset.

Iris-injected HAL button states verified no capture before KEY0, one request per
press, no repeats while held, KEY1 ignored, and a second request after a new KEY0
press. The LCD framebuffer remained byte-for-byte unchanged while waiting.
Detailed local reports are `build-coco-vsi/cpu_reference.json`,
`build-coco-vsi/coco-button-fvp-check.json` and the adjacent FVP log. Automated
validation did not exercise the Windows camera or physically click the GUI.
