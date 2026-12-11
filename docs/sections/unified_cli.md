<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# 统一命令行 `mlek.py`

`mlek.py` 将资源准备、模型编译、固件构建、运行和 FPGA 打包串成同一套命令。一个业务用例
可以包含多个 variant，分别指定框架、目标、片上内存和输入方式。

命令行选项、适用子命令和默认值见 [总入口参数表](../../README.md#命令行参数)。

## 快速上手（3 步跑通）

1. 拉取代码和子模块，然后进入仓库根目录。

   ```sh
   git clone --branch refactor/unified-cli --recurse-submodules https://github.com/Yoru3103/ml-embedded-evaluation-kit.git
   cd ml-embedded-evaluation-kit
   ```

   如果已有当前分支的检出，进入该目录后执行 `git submodule update --init --recursive`。

2. 安装宿主 Python、交叉编译器和用于仿真的 FVP。自动探测不到工具或需要固定版本时，在
   `configs/machine.local.toml` 填写所用宿主的路径，见 [本机工具链与 FVP 配置](../../README.md#本机工具链与-fvp-配置)。

3. 使用统一入口单独准备环境，再构建和运行带默认资源的图像分类用例。以下为 Windows 命令，
   Linux／WSL 使用 `python3 mlek.py`。`setup` 会按预设准备依赖和默认资源。

   ```powershell
   py -3.12 .\mlek.py setup img_class --variant tflm_fvp
   py -3.12 .\mlek.py build img_class --variant tflm_fvp
   py -3.12 .\mlek.py run img_class --variant tflm_fvp
   ```

   一键执行可用 `python mlek.py all <usecase> --run`。`all` 依序执行 `setup`、`compile`
   和 `build`，`--run` 追加运行阶段。对于 FPGA，使用对应 variant 和 `--package` 生成
   SD 卡文件。自定义模型按照用例说明在 `setup` 和 `build` 之间执行 `compile`。下列命令
   分别列出用例、查看生效配置和预览构建命令。

   ```sh
   python mlek.py list
   python mlek.py list img_class
   python mlek.py show img_class --variant tflm_fvp
   python mlek.py build img_class --variant tflm_fvp --dry-run
   ```

## 三层配置与参数修改方式

| 文件 | 是否必须 | 用途 |
| --- | --- | --- |
| `configs/machine.local.toml` | 可选（默认路径可不建） | 本机工具链、FVP、默认并行数、VSI 地址和摄像头编号。默认值与自动探测规则见 `configs/machine.example.toml`。 |
| `configs/usecases/<usecase>.toml` | 已有（受 Git 管理） | 用例主配置，包含模型、固件、运行方式以及该用例全部可用的 `--variant`（定义在 `[variants.<名称>]` 下）。 |
| `configs/usecases/<usecase>.local.toml` | 可选（按需新建） | 个人长期覆盖。**无需整份复制粘贴主配置**，新建空文件并**只写要改的那几行**即可；此文件已被 Git 忽略。 |

### 如何查看可用 `--variant` 和生效配置

1. **查看某用例的全部 `--variant` 及说明**：
   ```sh
   python mlek.py list qrcode
   ```
   也可以直接打开 `configs/usecases/<usecase>.toml`，每个 `[variants.<名称>]` 就是一个可传给 `--variant` 的预设名。
2. **查看当前用例/预设下全部生效字段及默认值**：
   ```sh
   python mlek.py show qrcode --variant pte_fvp_dedicated
   ```
   输出的 JSON 显示当前预设和本地覆盖后的配置。适用字段可通过 `.local.toml` 或 `--set section.key=value` 覆盖。用例专属参数及生效阶段见各模块指南。
3. **查看各子命令自身的命令行选项**：
   ```sh
   python mlek.py run --help
   python mlek.py build --help
   ```

### 常见修改项速查（想改什么去哪改）

| 想修改的内容 | 写在哪里 | 示例字段 |
| --- | --- | --- |
| 换预设（TFLM/PTE、FVP/FPGA、内存模式、VSI/UART） | 命令行 `--variant <名称>` | `--variant pte_fpga_dedicated` |
| 改本机编译器 / FVP / 编译线程数 / WSL 摄像头 IP | `configs/machine.local.toml` | `[machine.windows] atfe_bin`、`fvp_path`、`default_jobs`、`[machine.wsl] vsi_host` |
| 换测试图片 / 音频、标签、尺寸、类别数、缩放方式 | `configs/usecases/<usecase>.local.toml` 或 `--set` | `build.input_path`、`build.labels_path`、`build.image_size` / `image_width` / `image_height`、`build.num_classes`、`build.resize_mode` |
| 换已编译模型、激活池大小、Timing Adapter、PMU 分组 | `configs/usecases/<usecase>.local.toml` 或 `--set` | `build.model_path`、`build.activation_buf_sz`、`build.ta_config_file`、`build.pmu_group`、`build.cache_size_kib` |
| 改用例专属 CMake 参数（阈值、OBB、输入模式等） | `configs/usecases/<usecase>.local.toml` 或 `--set` | `build.cmake_options.<KEY>`（具体键名用 `show` 查看） |
| 改源权重、校准集、量化/输出反量化方式、Vela 参数 | `configs/usecases/<usecase>.local.toml` 或 `--set` | `model.source_model`、`model.calibration_dir`、`model.preprocessing`、`model.output_type`、`model.extra_args` |
| 改 FVP 超时、无头模式、fast 模式、VSI/UART 端口 | `configs/usecases/<usecase>.local.toml` 或 CLI 参数 | `run.vsi_port`、`run.vsi_resize_mode`、`run.uart_port`、`run.headless`、`run.fast` |

CLI 先合并本机设置，再应用用例主配置、所选 variant、个人配置和个人 variant。`[*.windows]`、
`[*.linux]` 和 `[*.wsl]` 指定平台覆盖，WSL 先继承 Linux 层。临时改一次可以直接在命令行传
`--set section.key=value`，无需创建 `.local.toml`。路径可相对于仓库根目录，绝对路径也可用。
涉及模型的覆盖应在 `compile`、`build` 及对应运行命令中保持一致。

```toml
# configs/usecases/coco_detection.local.toml（只需写要覆盖的字段，不必复制主文件）
[model]
source_model = "resources_downloaded/coco_detection/source/best_int8.tflite"

[build]
input_path = "resources/coco_detection/samples/000000058350.jpg"

[variants.vsi_camera.run]
vsi_port = 6000
```

```sh
# 临时覆盖单个参数，不改任何文件
python mlek.py build img_class --variant tflm_fvp --set build.input_path=resources/img_class/samples/dog.bmp
python mlek.py show coco_detection --variant vsi_camera --set run.vsi_port=6002
```

默认固件位于 `build/<usecase>/<variant>/bin/`，编译产物及模型合同位于
`build/models/<usecase>/<variant>/`，部分用例在配置中指定了其他路径。切换主机或工具链时，
可用 `build.build_dir` 为每套工具链指定独立目录，避免复用其他主机的 CMake 缓存。

## Windows、Linux 和 WSL

CLI 通过 Python 主机平台识别原生 Windows，在 Linux 上通过 `WSL_DISTRO_NAME` 或内核版本中的
Microsoft 标识识别 WSL。用 `--platform linux|wsl|windows` 可显式选择配置层和命令生成方式，
常用于 `show` 和 `--dry-run`。实际执行时应在对应主机运行命令。

Windows 的 `setup` 通过 Python 3.12 准备和维护以下环境。所需包及其版本满足要求时直接复用，
并按所选预设补齐专属依赖和默认资源。

| 环境 | 用途 |
| --- | --- |
| `resources_downloaded/windows/env` | TFLM、Vela、代码生成和对应的主机辅助程序 |
| `resources_downloaded/windows-executorch/env` | ExecuTorch、PTE 检查、代码生成和对应的主机辅助程序 |
| `resources_downloaded/windows-tools/env` | CMake、Ninja |

Windows 上 TFLM 使用 AC6 或 ATFE，ExecuTorch 使用 ATFE 或 GNU。用例通常默认 ATFE，可在
`[build.windows]` 设置 `toolchain`。Linux/WSL 通常使用 GNU 交叉工具链及
`resources_downloaded/env`。MiniMind2 使用 ATFE，阶段分析需要 Arm LLVM 链接器。
需要 onnx2tf 的 variant 可在 Linux/WSL 准备独立的
`resources_downloaded/env-onnx2tf`。CPU 版 `ad --variant native` 使用 Linux/WSL 主机的
GCC，直接运行生成的主机程序。

Windows 可原生执行 Vela，例如 `python mlek.py compile coco_detection --variant tflm_fvp_dedicated`。
统一权重导出（含 PT2E 和 onnx2tf）、QR QOperator、手部姿态 PT2E、手势 `fastcache_384k`
和 `asr_zh` 重新导出在 Linux／WSL 执行。二维码默认 `setup` 会下载固定版本的量化 PT2、预编译 PTE
和构建报告，接着即可 `build`。`all` 在默认配置下会跳过模型编译。需要自行导出 PTE 时，Windows 会给出 WSL 命令。
Windows `img_class/et_fvp` 的 `setup` 准备运行环境，预编译 PTE 按 `show` 中的路径放置。

### 已发布模型的命名

量化模型采用 `<模型名>_<宽>x<高>_<精度>.<格式>`。编译产物采用
`<模型名>_<宽>x<高>_<NPU和配置>_<内存模式>[_<cache大小>].<格式>`。
仅 Dedicated SRAM 附加 cache 大小，单位写为 `kib`。浮点输出版本在扩展名前追加 `_fp32out`。
图像模型保留宽高，语音和语言模型改用影响部署的输入规格，例如采样窗口或上下文长度。

二维码的模型名前缀为 `qrcod`。例如，`qrcod_256x256_int8.tflite` 是量化输入，
`qrcod_256x256_u85_1024_dedicated_384kib.pte` 是编译产物。
发布模型集中放在独立仓库的 `models/<usecase>/` 下。每个用例的模型清单固定下载提交与 SHA-256，
`setup` 按预设下载所需文件。 [模型仓库](https://github.com/Yoru3103/mlek-models) · [二维码模型清单](../../configs/models/qrcode.toml)

### 通过 setup 获取预编译模型

`qrcode`、`ad`、`asr`、`coco_detection`、`gesture_detection`、`img_class`、`inference_runner`、
`kws`、`kws_asr`、`noise_reduction`、`object_detection`、`pico_face` 和 `vww` 的默认预设提供编译产物。
例如，首次准备图像分类用例后可直接构建固件。

```sh
python mlek.py setup img_class
python mlek.py build img_class
```

量化输入保存在 `resources_downloaded/<usecase>/quantized/`，默认编译产物随契约安装到该预设的
`model.output_dir`。KWS+ASR 下载关键词模型和语音识别模型，构建时一并校验。其他预设按 `show`
显示的模型来源准备。 [各用例的固定版本与 SHA-256](../../configs/models)

### WSL 编译模型，Windows 构建固件

WSL 和 Windows 操作同一份检出时，`build/models/<usecase>/<variant>` 指向同一目录。
分别使用两份检出时，可在 WSL 检出的 `configs/machine.local.toml` 中配置共享模型根目录。
以下示例的 Windows 检出位于 `D:\work\mlek-client`。

```toml
[machine.wsl]
model_output_root = "/mnt/d/work/mlek-client/build/models"
```

例如，WSL 的 `compile qrcode --variant pte_fvp_shared` 会将 PTE、导出报告和标签写入该目录下的
`qrcode/pte_fvp_shared/`。Windows 的 `build` 使用默认模型目录即可，阈值等固件参数可独立修改。
两份检出的固件仍各自生成到 `build/<usecase>/<variant>`。显式设置的 `model.output_dir`
优先于共享根目录。模型或标签保存在输出目录之外时，确保 Windows 也能访问这些文件。

```powershell
# WSL 模型导出完成后，在 Windows 检出执行
python mlek.py setup qrcode --variant pte_fvp_shared
python mlek.py build qrcode --variant pte_fvp_shared --set build.cmake_options.qrcode_SCORE_THRESHOLD=0.3
```

在 WSL 中准备预设所需的模型、校准文件和工具环境后运行以下示例。

```sh
python3 mlek.py setup hand_pose --variant pte_fvp_dedicated --platform wsl
python3 mlek.py compile hand_pose --variant pte_fvp_dedicated --platform wsl \
  --set model.pt2pte_path=/path/to/pt2pte-toolchain/src model.vela_config=/path/to/vela.ini
python3 mlek.py setup gesture_detection --variant fastcache_384k --platform wsl
python3 mlek.py compile gesture_detection --variant fastcache_384k --platform wsl
python3 mlek.py setup qrcode --variant pte_fvp_shared --platform wsl
python3 mlek.py compile qrcode --variant pte_fvp_shared --platform wsl
python3 mlek.py setup asr_zh --variant zh_fvp_dedicated --platform wsl
python3 mlek.py compile asr_zh --variant zh_fvp_dedicated --platform wsl \
  --set model.mode=asr_zh model.sub_action=prepare model.source_model=/path/to/zipformer
```

`hand_pose` 的 PT2E 导出依赖支持 `pose_output="split"` 与 `load_image_list` 的
`pt2pte-toolchain` 版本，并使用包含 `Ethos_U85_SYS_DRAM_1024` 的 Vela INI。
用 `model.pt2pte_path`、`model.vela_config`、`model.source_model` 和
`model.calibration_list` 分别指定工具源码、INI、权重和校准清单。
`asr_zh` 的常规配置读取预编译 PTE。上例切换到导出模式，需要准备 Zipformer 源模型和导出器
依赖。使用配套模型文件时需匹配版本，例如 MiniMind2 的 tokenizer 和 128-token
PTE 的 KV 偏移。默认配置中的 128-token 激活池为 `0x001B0000`，64-token 使用 `0x00180000`。
详见 [MiniMind2 部署说明](../../source/app/use_case/minimind2_small/README.md)。

使用 onnx2tf 从 ONNX 导出 QR TFLite 时，在 WSL 中运行以下命令。提供与默认二维码尺寸和
校准数据匹配的 ONNX 文件。对模型尺寸或校准路径的自定义设置可写入个人配置。

```sh
python3 mlek.py setup qrcode --variant tflm_fvp_dedicated --platform wsl \
  --set setup.onnx2tf_venv=true 'setup.extra_packages=["onnx","onnxruntime","ai-edge-litert"]'
python3 mlek.py compile qrcode --variant tflm_fvp_dedicated --platform wsl \
  --set model.mode=export_model model.source_model=/path/to/best.onnx \
  'model.extra_args=["--tflite-backend","onnx2tf"]'
```

## WSL + Windows 摄像头 VSI 采集

原生 Windows 和原生 Linux 的摄像头服务与 FVP 位于同一个主机系统。`mlek.py run` 会启动本机
服务并在退出时清理。WSL 中运行的 Linux FVP 位于 WSL 虚拟环境，Windows 摄像头通常未作为
Linux 视频设备暴露。由 Windows 打开摄像头并提供 VSI 帧，WSL 通过 TCP 读取。

先在 WSL 准备并构建目标 variant。首次在 Windows 使用摄像头时，先准备摄像头依赖
（可执行该 variant 的 `setup`）。Windows 原生 FVP 若需要 Python 扩展模块，在本机配置中
填写 `machine.windows.fvp_python_extensions`，指向 Python 3.9 的 `DLLs` 目录。
使用 KEY0 的 variant 还需要支持按键的 FVP。参见 [VSI 示例说明](../../scripts/vsi/README.md)。

**第 1 步，在 Windows 启动摄像头服务。** 按需将下例中的用例和 variant 替换成
`--usecase <name> --variant <variant>` 所指的实际名称。

```powershell
python scripts/vsi/start_windows_camera_server.py --usecase gesture_detection --variant vsi_camera_letterbox --preview
```

**第 2 步，在 WSL 启动已构建的 FVP 固件。**

```sh
python mlek.py run gesture_detection --variant vsi_camera_letterbox
```

等待 Windows 端报告监听成功。按键 variant 在 FVP 窗口点按 KEY0 采集一帧，`vsi_camera_fast`
由固件自动采集。摄像头服务默认监听 TCP 6000，两个终端须使用相同端口。可在 Windows 端传
`--port 6002`，并在 WSL 端设置 `--set run.vsi_port=6002`。如防火墙拦截，在 Windows
Defender 防火墙中为实际监听端口添加允许入站的 TCP 规则，并将来源范围限定于 WSL 网络。
使用组织管理的策略时，检查该规则和适用的 Hyper-V 防火墙策略。

- **NAT 模式**。保持 `vsi_host` 为空，CLI 会通过 `ip -4 route show default` 取得 Windows
  网关。也可将 Windows 的 WSL `vEthernet` 地址写入 `[machine.wsl]` 下的 `vsi_host`。
- **Mirrored 模式**。在 Windows 的 `%USERPROFILE%\.wslconfig` 的 `[wsl2]` 中设置
  `networkingMode=mirrored`，执行 `wsl --shutdown` 后重启 WSL。在
  `configs/machine.local.toml` 中指定环回地址。
  [Microsoft WSL 网络说明](https://learn.microsoft.com/windows/wsl/networking)

  ```toml
  [machine.wsl]
  vsi_host = "127.0.0.1"
  ```

- **认证**。Windows 辅助程序对非环回监听使用 `VSI_VIDEO_AUTHKEY`，未设置时会在共享检出的
  `resources_downloaded/.vsi-camera-key` 中生成随机密钥。WSL 读取同一文件。如果两端使用
  各自的检出，在两端终端中分别将 `VSI_VIDEO_AUTHKEY` 设为同一个私有值。
- **图像缩放**。通常让辅助程序从同一个 variant 读取 `run.vsi_resize_mode`。
  `--resize-mode crop` 裁剪后缩放，`--resize-mode letterbox` 保留长宽比并填充。
  手动覆盖时，摄像头、`run.vsi_resize_mode` 和固件的 `build.resize_mode` 应一致。
  普通摄像头 variant 使用 `crop`，`gesture_detection/vsi_camera_letterbox` 使用
  `letterbox`。

## 18 个业务用例速查

| 用例 | `source/app/use_case/` 目录 | 常用 variant | 典型命令 |
| --- | --- | --- | --- |
| `ad` | `ad` | `tflm_fvp_dedicated`、`native` | `python mlek.py all ad --variant native --run` |
| `asr` | `asr` | `tflm_fvp_dedicated`、`conformer_uart_fvp` | `python mlek.py all asr --variant tflm_fvp_dedicated --run` |
| `asr_zh` | `asr_zh` | `zh_fvp_dedicated`、`vsi_audio` | `python mlek.py all asr_zh --variant zh_fvp_dedicated --run` |
| `coco_detection` | `yolov8_detection` | `tflm_fvp_dedicated`、`vsi_camera` | `python mlek.py all coco_detection --variant tflm_fvp_dedicated --run` |
| `gesture_detection` | `yolov8_detection` | `pte_fvp_dedicated`、`vsi_camera_letterbox` | `python mlek.py all gesture_detection --variant pte_fvp_dedicated --run` |
| `hand_pose` | `yolov8_pose` | `pte_fvp_dedicated`、`semihost_fvp` | `python mlek.py all hand_pose --variant semihost_fvp --run` |
| `img_class` | `img_class` | `tflm_fvp`、`vsi_camera` | `python mlek.py all img_class --run` |
| `inference_runner` | `inference_runner` | `tflm_fvp_dedicated`、`tflm_fvp_dynamic` | `python mlek.py all inference_runner --variant tflm_fvp_dynamic --run` |
| `kws` | `kws` | `tflm_fvp_dedicated`、`tflm_fpga_shared` | `python mlek.py all kws --variant tflm_fpga_shared --package` |
| `kws_asr` | `kws_asr` | `tflm_fvp_dedicated`、`tflm_fpga_shared` | `python mlek.py all kws_asr --run` |
| `kws_zh` | `kws_zh` | `fvp_dedicated`、`uart_fpga` | `python mlek.py all kws_zh --variant fvp_dedicated --run` |
| `minimind2_small` | `minimind2_small` | `test_fvp_ctx64`、`demo_fvp_ctx128` | `python mlek.py all minimind2_small --variant demo_fvp_ctx128 --run` |
| `noise_reduction` | `noise_reduction` | `tflm_fvp_dedicated`、`fvp_save_wav` | `python mlek.py all noise_reduction --variant fvp_save_wav --run` |
| `object_detection` | `object_detection` | `tflm_fvp_dedicated`、`tflm_fpga_shared` | `python mlek.py all object_detection --run` |
| `pico_face` | `pico_face` | `fvp_preview_8step`、`fpga_uart_image` | `python mlek.py all pico_face --variant fvp_preview_8step --run` |
| `qrcode` | `qrcode` | `pte_fvp_dedicated`、`semihost_fvp` | `python mlek.py all qrcode --variant semihost_fvp --run` |
| `tinystories` | `tinystories` | `test_fvp`、`demo_fvp` | `python mlek.py all tinystories --variant test_fvp --run` |
| `vww` | `vww` | `tflm_fvp_dedicated`、`tflm_fpga_shared` | `python mlek.py all vww --run` |

`inference_runner/tflm_fvp_dynamic` 在启动 FVP 时加载模型，可通过
`--set build.input_path=path/to/input.bin` 同时加载按输入顺序打包的张量。
`noise_reduction/fvp_save_wav` 将 `denoised_*.wav` 写入固件构建目录。

## 常驻交互与 `send`

静态 variant 处理固件内置样本，VSI 摄像头和音频 variant 通过主机服务接收数据。
Semihost 文件和 UART 文件 variant 会常驻等待请求，另开终端执行 `send`，并选择与正在运行的
固件相同的 variant。

- **FVP Semihost**。先执行 `python mlek.py run hand_pose --variant semihost_fvp`，再发送图片。
  `send` 将请求写入该固件构建目录的 `demo-input/`。支持摄像头的 variant 可用 `camera`
  代替文件路径。

  ```sh
  python mlek.py send hand_pose resources/yolov8_pose/samples/test03.jpg --variant semihost_fvp
  ```

- **FVP UART**。先执行 `python mlek.py run asr --variant conformer_uart_fvp`，再将 WAV 发送到
  FVP 显示的 UART0 TCP 端口。以下示例使用默认的 5000。

  ```sh
  python mlek.py send asr resources/asr/samples/another_door.wav --variant conformer_uart_fvp --port TCP --host 127.0.0.1:5000
  ```

- **FPGA UART**。使用板卡 variant 完成构建和 `package`，将生成的固件加载到 MPS4，
  在 Windows 上用 `--port COMx` 连接对应串口。先关闭占用该串口的终端程序。
  Pico-face 的 `send` 会接收设备生成的图像，位置参数是主机文件名，输出位于
  `build/logs/pico_face_logs/out/`。

  ```powershell
  python mlek.py send kws_zh resources/kws_zh/samples/01_hi_xiaowen.wav --variant uart_fpga --port COM5
  python mlek.py send pico_face output.png --variant fpga_uart_image --port COM5
  ```

- **LLM 对话**。MiniMind2 和 TinyStories 的 demo 使用各自的 UART 对话协议。在 FVP 启动后连接
  `run.uart_port`，在 FPGA 上使用串口客户端。参见 [MiniMind2 客户端](../../source/app/use_case/minimind2_small/README.md)
  和 [TinyStories 用例](../../source/app/use_case/tinystories/README.md)。

## 向后兼容

原有 `.sh`、`.ps1`、`set_up_default_resources.py`、`build_default.py` 和
`scripts/export_*.py` 完整保留，仍可按原有文档独立运行。它们也是核对统一 CLI 中模型、
参数和板卡行为的基线。
