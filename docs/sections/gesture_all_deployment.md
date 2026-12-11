<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# 全类别手势模型：统一导出与 CMake 构建

## 统一 CLI 使用指南

从仓库根目录执行命令。环境与工具路径见 [统一 CLI 手册](unified_cli.md)，预设来自 [`gesture_detection.toml`](../../configs/usecases/gesture_detection.toml)。

### 预设与功能

| 预设 | 框架 | 内存模式 | 目标 | 输入或功能 | 模型来源 |
| --- | --- | --- | --- | --- | --- |
| `pte_fvp_dedicated`（默认） | ExecuTorch | Dedicated 384 KiB | FVP | 10 类静态图片 | `setup` 下载预编译 PTE |
| `pte_fpga_dedicated` | ExecuTorch | Dedicated 384 KiB | MPS4 FPGA | 10 类静态图片 | 自备预编译 PTE |
| `pte_fvp_shared` | ExecuTorch | Shared | FVP | 10 类静态图片，method pool 在 DDR | 自备预编译 PTE |
| `tflm_fvp_dedicated` | TFLM | Dedicated 384 KiB | FVP | 10 类静态图片 | `setup` 下载量化 TFLite，再执行 `compile` |
| `tflm_fpga_dedicated` | TFLM | Dedicated 384 KiB | MPS4 FPGA | 10 类静态图片 | 自备预编译 TFLite |
| `vsi_camera` | ExecuTorch | Dedicated 384 KiB | FVP | 33 类摄像头，KEY0 拍摄 | 自备预编译 PTE |
| `vsi_camera_fast` | ExecuTorch | Dedicated 384 KiB | FVP | 33 类摄像头，连续采集 | 自备预编译 PTE |
| `vsi_camera_letterbox` | ExecuTorch | Dedicated 384 KiB | FVP | 33 类摄像头，KEY0 拍摄并 letterbox | 自备预编译 PTE |
| `fastcache_384k` | ExecuTorch | Dedicated 384 KiB | FVP | 10 类静态图，Linux／WSL 重新编译 PTE | 自备权重 → 重新编译 PTE |

### 首次构建和运行

运行 `python mlek.py setup gesture_detection` 下载 10 类量化 PT2、预编译 PTE 和契约，随后可直接
`python mlek.py build gesture_detection`。测试图和标签随仓库提供。运行后查看检测框和类别。

```sh
python mlek.py all gesture_detection --variant pte_fvp_dedicated --run
```

摄像头预设需要 **33 类 PTE 和对应标签**。准备齐后使用 `python mlek.py all gesture_detection --variant vsi_camera_letterbox --run`，在 FVP 窗口按 KEY0 拍摄。WSL 使用 Windows 摄像头时，先按 [VSI 指南](../../scripts/vsi/README.md) 启动 Windows 端服务。FPGA 静态固件选 `pte_fpga_dedicated` 或 `tflm_fpga_dedicated` 并使用 `--package`。

### 已有模型和构建环境

默认静态预设直接加载预编译模型。只改固件或静态样本后，执行：

```sh
python mlek.py build gesture_detection --variant pte_fvp_dedicated
python mlek.py run gesture_detection --variant pte_fvp_dedicated
```

`fastcache_384k` 是独立的权重重编预设。首次在 Linux／WSL 编译后，保留该预设输出的 PTE 和 `compile_contract.json`，后续可以直接构建。

### 用例参数

默认值以 `pte_fvp_dedicated` 预设为例，其他预设和本机覆盖可用 `show` 查看。
公共 CLI 选项见 [总入口参数表](../../README.md#命令行参数)。表中配置键可用 `--set` 临时覆盖，
也可按下节写入该用例的 `.local.toml`。

| 参数 | 默认值或来源 | 生效阶段 | 可选值与用途 |
| --- | --- | --- | --- |
| `model.source_model` | 默认 10 类 Dedicated PTE，完整路径见 `show` | 模型准备、构建 | 静态预设使用预编译 10 类模型，摄像头预设用 33 类模型，`fastcache_384k` 读取待编译的权重。 |
| `build.input_path`、`build.image_size` | `resources/gesture_detection/samples`、`320` 像素 | 构建 | 静态图或目录，以及方形模型的输入边长。 |
| `build.labels_path`、`build.num_classes` | 静态为 `resources/gesture_detection/labels.txt`、`10`，VSI 为 33 类模型标签、`33` | 构建 | 标签文件、类别数和模型输出必须匹配。 |
| `build.resize_mode`、`run.vsi_resize_mode` | 通常 `crop`，`vsi_camera_letterbox` 两者均为 `letterbox` | 构建、运行 | 前者控制静态样本预处理，后者控制 VSI 视频。选用与模型校准时相同的方式。 |
| `build.cmake_options.yolov8_detection_SCORE_THRESHOLD`、`build.cmake_options.yolov8_detection_NMS_THRESHOLD`、`build.cmake_options.yolov8_detection_MAX_DETECTIONS` | `0.25`（CMake）、`0.45`、`20` | 构建 | 分别设置置信度、NMS IoU 和最多保留框数。 |
| `build.cmake_options.yolov8_detection_CAMERA_INPUT`、`build.cmake_options.yolov8_detection_BUTTON_CAPTURE` | 静态预设均为 `false`，摄像头预设启用前者 | 构建 | 切换输入和 KEY0 触发。`vsi_camera_fast` 连续采集，其他摄像头预设按键采集。 |
| `run.vsi_port`、`--image` | VSI 端口取机器配置，模板为 `6000`，默认摄像头 | 运行 | 更改视频服务端口或提供测试图。WSL 连接外部服务时，在服务端配置输入和端口。 |

```sh
python mlek.py build gesture_detection --variant pte_fvp_dedicated --set build.cmake_options.yolov8_detection_SCORE_THRESHOLD=0.3
```

### 本地配置

新建 `configs/usecases/gesture_detection.local.toml`，粘贴需要覆盖的项。Git 会忽略这个文件，修改只对下方指定的预设生效。

```toml
[variants.pte_fvp_dedicated.model]
source_model = "resources_downloaded/gesture_detection/pte_Dedicated_Sram/best.pte"

[variants.pte_fvp_dedicated.build]
input_path = "resources/gesture_detection/samples"
```

更换模型时保持 `labels_path`、`num_classes`、`image_size` 与实际模型一致。切换 Shared 或 TFLM 时，先选相应预设，再为该预设指定模型路径。

```sh
python mlek.py show gesture_detection --variant pte_fvp_dedicated
```

`show` 可核对合并后的配置。路径从仓库根目录解析，也可以填写本机绝对路径。

> 下文保留模型与应用说明，以及手工构建或旧脚本的参考步骤。

模型转换统一使用 `scripts/export_model.py`，固件使用 CMake。
专用 Python 部署入口及其准备、导出、构建模块已移除。
已存在的模型、校准图片和报告保留，但新导出使用独立目录，避免混入旧产物。

## 当前输入

所有命令在 WSL 的工程根目录执行：

```bash
cd /home/xx/ml-embedded-evaluation-kit
unset PYTHONHOME
source resources_downloaded/env/bin/activate
```

- 模型：`resources_downloaded/gesture_detection/gesture_33.pt`。
- 类型：非 end-to-end YOLO Detect，320×320 RGB，33 类；不是图像分类模型。
- 本次训练数据：`resources_downloaded/gesture_all_source/dataset/`。
- 原始图片：`images/train` 2299 张、`images/val` 540 张、`images/test` 528 张。
- 原始 YAML 中 `path` 仍是服务器路径；PTE 命令直接指定本机图片目录，不依赖该字段。

## 量化和编译为 PTE

```bash
python scripts/export_model.py \
    --model resources_downloaded/gesture_detection/gesture_33.pt \
    --to pte \
    --output-dir resources_downloaded/gesture_detection/exported_33_fulltrain_320 \
    --calibration-dir resources_downloaded/gesture_all_source/dataset/images/train \
    --validation-dir resources_downloaded/gesture_all_source/dataset/images/val \
    --calibration-limit 0 \
    --validation-limit 540 \
    --seed 0 \
    --image-size 320 \
    --preprocessing letterbox \
    --io-layout nhwc \
    --target ethos-u85-1024 \
    --vela-config scripts/vela/default_vela.ini \
    --system-config Ethos_U85_SYS_DRAM_Mid_1024 \
    --memory-mode Dedicated_Sram \
    --arena-cache-size 393216 \
    --max-planned-memory 4194304 \
    --threads 4
```

`--calibration-limit 0` 使用目录内全部图片，递归读取 jpg/jpeg/png/bmp。
上面使用全部 2299 张 train 图片校准，全部 540 张 val 图片检查，test 保留评估。
不需要为 PTE 校准传入 YOLO 标注文件。验证是 FP32 与主机 PT2E 的数值检查，
使用主机模型输出。默认 `--min-equivalent-box-iou 0.75`，两版最高分结果同类且框重叠
达到门限时，`--max-score-drop 0.20` 比较两版最高分。报告中同时保留原候选掉分、
类别与候选点变化、框 IoU。检查失败时查看 `pte_Dedicated_Sram/gesture_33.json`。
如果决定放宽门限，应明确记录；门限变化不改善量化质量。

原先 `gesture_detection_all/calibration` 的 280 张已预处理图片仍可使用；
切换到上面的原始 train 目录即可扩大校准集。上述 letterbox 是本次建议配置，
旧 280 张图片使用 mlek-crop，两种结果不能只归因于校准数量变化。
若只比较校准数量，应保持原有 `--preprocessing mlek-crop` 和固定验证集。
更多数据应补充不同人员、手形、距离、光照、背景及无手势场景，验证集保持独立。
模型看到的是输入像素，预处理还需与实际 VSI 相机路径核对。

成功产物：

```text
resources_downloaded/gesture_detection/exported_33_fulltrain_320/
  export_report.json
  labels.txt                         # 下方从 checkpoint 生成
  pte_Dedicated_Sram/
    best.pte
    best.json
    best_graphs/{float,quantized}.pt2
```

普通 Detect 路线内部进行 INT8 量化，输入/输出接口仍为 FP32：
输入 `[1,320,320,3]` RGB /255，输出 `[1,37,2100]` 为归一化 XYWH 与类别概率。
不要在固件重复 sigmoid。导出失败时旧 `.pte` 可能仍存在，应核对报告状态和生成时间。

## 按 checkpoint 顺序生成标签

使用模型本身的类别顺序，不能使用旧十类 `resources/gesture_detection/labels.txt`：

```bash
python - <<'PY'
from pathlib import Path
from ultralytics import YOLO
model = YOLO('resources_downloaded/gesture_detection/gesture_33.pt')
output = Path('resources_downloaded/gesture_detection/exported_33_fulltrain_320')
output.mkdir(parents=True, exist_ok=True)
(output / 'labels.txt').write_text(
    '\n'.join(model.names[i] for i in range(len(model.names))) + '\n', encoding='utf-8')
print('classes:', len(model.names))
PY
```

## 构建 VSI / FVP 的 ExecuTorch 固件

先确认本次导出成功，且 `best.json` 的 `planned_total_bytes` 不超过下方 4 MiB
method pool。该 pool 不等于整机 RAM；NPU scratch 单独分配。

```bash
cmake -S . -B build-gesture33-pte-vsi \
    -DCMAKE_TOOLCHAIN_FILE="$PWD/scripts/cmake/toolchains/bare-metal-gcc.cmake" \
    -DMLEK_PYTHON_VENV="$PWD/resources_downloaded/env" \
    -DTARGET_PLATFORM=mps4 \
    -DTARGET_SUBSYSTEM=sse-320 \
    -DFPGA_PLATFORM_SSE_320=OFF \
    -DML_FRAMEWORK=executorch \
    -DUSE_CASE_BUILD=yolov8_detection \
    -DUSE_SINGLE_INPUT=ON \
    -DETHOS_U_NPU_ENABLED=ON \
    -DETHOS_U_NPU_ID=U85 \
    -DETHOS_U_NPU_CONFIG_ID=Z1024 \
    -DETHOS_U_NPU_MEMORY_MODE=Dedicated_Sram \
    -DETHOS_U_NPU_CACHE_SIZE=393216 \
    -DETHOS_U_NPU_TIMING_ADAPTER_ENABLED=ON \
    -DTA_CONFIG_FILE="$PWD/scripts/cmake/timing_adapter/ta_config_u85_sys_dram_mid.cmake" \
    -DFVP_VSI_ENABLED=ON \
    -DBUILD_FVP_TESTS=OFF \
    -DINTERACTIVE_MODE=OFF \
    -DSEMIHOSTING_ENABLED=OFF \
    -Dyolov8_detection_CAMERA_INPUT=ON \
    -Dyolov8_detection_BUTTON_CAPTURE=ON \
    -Dyolov8_detection_MODEL_PATH="$PWD/resources_downloaded/gesture_detection/exported_33_fulltrain_320/pte_Dedicated_Sram/best.pte" \
    -Dyolov8_detection_LABELS_YAML_FILE="$PWD/resources_downloaded/gesture_detection/exported_33_fulltrain_320/labels.txt" \
    -Dyolov8_detection_FILE_PATH="$PWD/resources_downloaded/gesture_all_source/dataset/images/val" \
    -Dyolov8_detection_IMAGE_SIZE=320 \
    -Dyolov8_detection_NUM_CLASSES=33 \
    -Dyolov8_detection_INFER_LAYOUT_FROM_SHAPE=ON \
    -Dyolov8_detection_BOX_COORDINATES=normalized \
    -Dyolov8_detection_INPUT_IS_GRAYSCALE=OFF \
    -Dyolov8_detection_OBB=OFF \
    -Dyolov8_detection_SCORE_THRESHOLD=0.25 \
    -Dyolov8_detection_NMS_THRESHOLD=0.45 \
    -Dyolov8_detection_MAX_DETECTIONS=20 \
    -Dyolov8_detection_DISPLAY_DOWNSCALE=2 \
    -Dyolov8_detection_ACTIVATION_BUF_SZ=0x00400000 \
    -Dyolov8_detection_ET_METHOD_MEMORY_IN_DDR=ON

cmake --build build-gesture33-pte-vsi --target mlek_yolov8_detection -j8
```

`FILE_PATH` 满足当前无条件样本代码生成；VSI 运行时使用摄像头帧。
`INFER_LAYOUT_FROM_SHAPE=ON` 对本次原生 NHWC 输入必需，避免写成 NCHW。
标签数和顺序必须与 checkpoint 一致。编号与颜色由检测显示代码绘制，默认启用。

启动 Windows VSI 摄像头服务后：

```bash
GESTURE_BUILD_DIR="$PWD/build-gesture33-pte-vsi" bash scripts/vsi/run_gesture_fvp320.sh
```

WSL 镜像网络可添加 `VSI_VIDEO_HOST=127.0.0.1`。按 KEY0 捕获并识别一帧。
