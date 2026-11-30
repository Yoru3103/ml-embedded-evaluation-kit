# Ethos-U85 模型部署与量化：算子转写、数值表示和底层执行原理

<!-- SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com> -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

整理日期：2026-11-25。对象：MobileNet、YOLO、中文 KWS、wav2letter、Conformer、
Zipformer、TinyStories、Pico-face、MiniMind。

本文围绕一个问题展开：**怎样把浮点网络变成 U85 能高效执行、并能保留任务能力的整数计算？**
模型履历仅作索引；重点解释表达式为什么需要改写、尺度如何影响精度，以及整数图最终如何执行。
实验范围、历史版本差异和待验证事项集中列在文末。

## 阅读导航

1. [部署链：各阶段究竟改变什么](#1-部署链各阶段究竟改变什么)
2. [整数计算：从量化公式到乘加与重缩放](#2-整数计算从量化公式到乘加与重缩放)
3. [U85 如何执行不同精度](#3-u85-如何执行不同精度)
4. [共享尺度：为什么数学等价的图会有不同量化效果](#4-共享尺度为什么数学等价的图会有不同量化效果)
5. [算子转写：核心案例与推导](#5-算子转写核心案例与推导)
6. [状态和边界：把逐次转换变成整数直通](#6-状态和边界把逐次转换变成整数直通)
7. [量化策略与评估](#7-量化策略与评估)
8. [常见问题：从现象追到计算机制](#8-常见问题从现象追到计算机制)
9. [九个模型的简要索引](#9-九个模型的简要索引)
10. [资料索引](#10-资料索引)
11. [验证边界、版本差异与待补工作](#11-验证边界版本差异与待补工作)

## 1. 部署链：各阶段究竟改变什么

### 1.1 两条部署链

![TFLM 与 ExecuTorch 两条部署链](assets/model_quantization/deployment_routes.png)

两条路线共享 Vela，但交给它的图来自不同前端。前端选择会改变融合、布局、
量化边界和非线性分解，因此相同权重导出的 TFLite 与 PTE 可以有不同的内存和数值表现。

### 1.2 四种表示，分别回答四个问题

| 表示 | 核心内容 | 适合回答的问题 |
|---|---|---|
| 原始/导出 FP32 图 | 网络数学关系 | 结构和权重转换是否正确？ |
| PT2E Q/DQ 图 | 浮点操作与模拟整数舍入、饱和 | 选定量化尺度后，网络质量如何？ |
| TOSA 整数图 | 整数类型、RESCALE、TABLE、布局和基础运算 | 非线性和重缩放怎样用整数表示？ |
| Vela 命令流与 PTE | 分块、调度、地址、编码权重、CPU/NPU 调用 | 硬件实际收到什么工作，状态如何跨调用保存？ |

PT2E 的基本过程可简写为：

```text
export → prepare_pt2e（插入观察器）→ 用真实数据运行
       → convert_pt2e（固化量化参数）→ 分区、TOSA、Vela、PTE
```

观察器收集分布并决定尺度；Q/DQ 图把舍入误差带入主机执行。
后端再把图内转换整理为整数张量和重缩放参数。
这一过程解释了为什么“主机量化参考”和“后端整数执行”是两个值得分别比较的层次。

来源：[本工程公共量化实现](../../scripts/model_export/common/quantization.py)、
[ExecuTorch 量化说明](https://docs.pytorch.org/executorch/stable/backends/arm-ethos-u/arm-ethos-u-quantization.html)、
[Vela 工作流程](https://arm-software.github.io/CMSIS-Ethos-U/main/vela/index.html)。

## 2. 整数计算：从量化公式到乘加与重缩放

### 2.1 scale 和 zero-point 给整数赋予物理意义

采用仿射量化时：

$$
q=\operatorname{clip}\left(\operatorname{round}(x/s)+z, q_{\min},q_{\max}\right),
\qquad \hat{x}=s(q-z).
$$

其中，`s` 是一个整数刻度对应的浮点间距，`z` 是浮点零所在的整数码。
例如 `s=0.02, z=-5` 时，整数 `q=20` 表示 `0.5`，`q=-5` 表示 `0`。

**整数码、scale、zero-point 必须一起理解。** 两个张量即使都是 INT8，若尺度不同，
相同整数码也代表不同数值；直接拼接、相加或反馈状态时，需要处理这种差异。

量化误差主要由两部分组成：

- **舍入**：范围内的连续值落到离散格点；最近舍入、未饱和时，误差上界约为 `s/2`。
- **裁剪**：范围之外的值挤到端点；保留更多极值可以减少裁剪，却会扩大 `s`，加重常见值的舍入。

这形成了校准的基本矛盾：**覆盖范围与有效分辨率需要共同选择。**

### 2.2 量化卷积/Linear 实际在计算什么

![量化卷积的宽累加与重缩放](assets/model_quantization/quantized_mac.png)

设输出通道为 `o`、归约维为 `k`，权重使用对称量化 `z_w=0`：

$$
y_o=\sum_k w_{o,k}x_k+b_o
\approx s_xs_{w,o}\left[\sum_k(q_{x,k}-z_x)q_{w,o,k}+q_{b,o}\right].
$$

偏置整数近似为：

$$
q_{b,o}=\operatorname{round}\left(\frac{b_o}{s_xs_{w,o}}\right).
$$

先在宽累加器中计算：

$$
A_o=\sum_k(q_{x,k}-z_x)q_{w,o,k}+q_{b,o},
$$

再映射到输出尺度：

$$
q_{y,o}=\operatorname{clip}\left(
\operatorname{round}\left(A_o\frac{s_xs_{w,o}}{s_y}\right)+z_y
\right).
$$

整数实现将比例 `s_x s_w / s_y` 编码为乘数与移位，概念上为：

$$
q_y=\operatorname{sat}\left(\operatorname{round}(A\cdot M/2^r)+z_y\right).
$$

因此一次“INT8 卷积”内部包含宽整数乘加和重缩放，最后才回到 INT8。
W8A16 也遵循同样的数学链，只是输入码域、累加路径和输出码域发生改变。

一个可手算的例子：`s_x=0.1, s_w=0.02, s_y=0.05`，取 `z_x=z_y=0`、无偏置，
`q_x=[10,20]`、`q_w=[3,-4]`：

```text
宽累加：A = 10×3 + 20×(-4) = -50
比例：  s_x×s_w/s_y = 0.04
输出：  q_y = round(-50×0.04) = -2
还原：  y ≈ -2×0.05 = -0.1
```

### 2.3 为什么权重常用对称，激活可以用非对称

对称权重令 `z_w=0`。展开一般点积：

$$
\sum(q_x-z_x)(q_w-z_w)
=\sum q_xq_w-z_x\sum q_w-z_w\sum q_x+Kz_xz_w.
$$

其中 `z_w Σq_x` 依赖运行时输入。令 `z_w=0` 可以消除这项；
固定权重的 `z_x Σq_w` 则更容易预处理或融入执行参数。

非对称激活适合偏向一侧的分布。例如 ReLU 后的数据集中在 `[0,R]`，
可以把较多整数刻度分配给正数，而不是预留一半负区间。

本地 `get_symmetric_quantization_config()` 的名称主要指权重：
实际配置为 **INT8 affine 激活、对称权重**。
A16W8 helper 则使用对称 INT16 激活，范围为 `[-32767,32767]`。

### 2.4 per-channel、per-row 与 per-tensor

![权重量化粒度对比](assets/model_quantization/channel_scales.png)

| 粒度 | 含义 | 收益与代价 |
|---|---|---|
| per-tensor | 整个张量一个尺度 | 参数简单；大值通道容易支配全部精度 |
| 权重 per-channel | 每个输出通道一组尺度 | 各通道独立利用码域，输出通道重缩放能承接这些尺度 |
| Linear 权重 per-row | 对 `[out,in]` 权重，每行一个尺度 | 通常对应每个输出特征；权重转置后要重新识别轴 |
| group-wise | 把一行/通道再拆成若干组 | 可进一步适配局部分布；需要对应算子和后端布局支持 |

权重 per-channel 不能直接解决输入激活各通道范围悬殊的问题。
前者控制每个输出通道的权重精度；后者仍可能使用单一激活尺度，见第 4 章。

来源：[本地量化配置实现](../../dependencies/executorch/backends/arm/quantizer/arm_quantizer.py)、
[LiteRT INT8 规范](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec)。
公式及手算例子为本文推导。

## 3. U85 如何执行不同精度

### 3.1 数据经过哪些硬件单元

![U85 功能单元与数据流](assets/model_quantization/u85_components.png)

这个结构把网络的两类工作连接起来：卷积与点积产生累加值，
输出侧进行重缩放和逐元素处理；编译器通过缓冲复用减少中间结果的外部读写。
U85 技术概述还说明，标准权重解码器侧重压缩，快速解码器提供另一种吞吐与编码选择。
[Arm U85 Technical Overview，§2.4–2.6](https://documentation-service.arm.com/static/67b5b9e6fdbd9d54ee93e7d0)。

### 3.2 W8A8：较小工作集与宽累加

W8A8 的典型卷积/Linear 输入和权重是 8 位，点积在更宽整数中累加，再重缩放回 8 位。
本地 Regor 5.2.0 的常规架构选择以 `Acc32` 为默认累加模式。
这让每个激活元素仅占 1 byte，在固定缓冲容量下能放入更多元素，方便分块和复用。

对普通 CNN，较紧的激活分布、卷积与 BN 融合、ReLU 截断通常有利于 W8A8。
MobileNet、DS-TCN、wav2letter 是理解这一条路线的入口。

### 3.3 W8A16：主要提高激活分辨率

![A8 与 A16 的分辨率和工作集](assets/model_quantization/precision_tradeoff.png)

对同样的对称范围 `[-R,R]`：

$$
s_{A8}\approx R/127,\qquad s_{A16}\approx R/32767.
$$

INT16 刻度约细 `32767/127 ≈ 258` 倍。范围内的细微差异更容易被保存，
对 attention 分数、残差、归一化结果和流式状态尤其有帮助。

代价来自多个环节：

| 环节 | A8 → A16 的变化 |
|---|---|
| 激活和同形状状态 | 每元素 1 byte → 2 bytes |
| 数据搬运 | 同样元素数需要更多字节 |
| 累加 | 常规 scaled 非 pooling/reduce-sum 路径可选择 `Acc48` |
| 累加缓冲记账 | 本地实现把 `Acc48` 按 64-bit 存储槽计算容量 |
| 非线性 | 16 位 TABLE 使用分段插值，误差结构发生改变 |
| 分块与调度 | 更大的工作集会改变可行 block、缓冲和融合方案 |

本地 `EstimateMacCyclesPerBlock()` 中，depthwise 与 depth-first 卷积的相关周期项
包含 `ifmBits/8`；part-kernel 路径中，8/16 位的 kernel divider 分别取 4/2。
**由此可以解释：在相同分块条件下，A16 会增加部分计算周期项；实际网络还要叠加布局、
解码、AO 和访存的影响。**

这里的 `INT48` 是数值/累加语义，64-bit 是相关存储记账方式；二者回答不同问题。
Attention 的两个动态输入还可能都是 INT16，所以“W8”主要描述常量 Linear/Conv 权重。

来源：本地固定版本源码
[架构选择](../../build/asr-zh-regression-20261103-bisect/vela-source/ethos_u_vela-5.2.0/ethosu/regor/architecture/ethosu85/ethos_u85.cpp)、
[周期模型](../../build/asr-zh-regression-20261103-bisect/vela-source/ethos_u_vela-5.2.0/ethosu/regor/architecture/ethosu85/ethos_u85_performance.cpp)。

### 3.4 W4A8：权重码域、存储编码与 MAC 分别看

W4A8 的模型语义是 **4-bit 权重、8-bit 激活**。
本地 helper 使用 `[-7,7]` 的对称权重码域，权重 scale 大致为 `max_abs/7`，
相同范围下比 W8 的 `max_abs/127` 粗约 18 倍。激活仍然使用 8 位。

在 PT2E 图中，权重可能由 INT8 容器承载，但只使用受限的 4-bit 数值范围。
之后才由后端处理类型、打包和编码。这解释了为什么检查 Python tensor 的 dtype
不能单独确定部署后的有效权重位宽。

需要区分三个层次：

![W4 数值语义、编码与执行](assets/model_quantization/w4_representation.png)

U85 的 FWD 有 4-bit/2-bit **索引**模式，分别查 16/4 个 8-bit 权重表项。
因此，4-bit 索引编码和均匀 4-bit 权重量化是两个概念：前者描述存储方式，
后者描述模型允许的权重数值与尺度。
[Arm U85 Technical Overview，§2.4](https://documentation-service.arm.com/static/67b5b9e6fdbd9d54ee93e7d0)。

W4A8 的直接机会是减少权重存储与流量；对 CNN 中激活占主导的层，收益会更依赖具体瓶颈。
后端当前公开文档把 8×4 列为有限支持路线。
[ExecuTorch 量化支持](https://docs.pytorch.org/executorch/stable/backends/arm-ethos-u/arm-ethos-u-quantization.html)。
YOLO 的在研记录模板放在 §7.4。

### 3.5 A8 与 A16 的 LUT 为什么差别很大

对 INT8 输入，一个点函数的输入码只有 256 种，可直接建立 `输入码 → 输出码` 的表。
对 INT16 输入，U85 的硬件 LUT 使用分段线性插值；可把它理解为“找区间 + 读基值与斜率 + 插值”。
硬件使用高 9 位选择区间、低 7 位定位区间内位置，表占 2 KiB。
[Arm U85 Technical Overview，§2.6.2](https://documentation-service.arm.com/static/67b5b9e6fdbd9d54ee93e7d0)。

TOSA 的 INT16 TABLE 则用 513 个控制点表达 512 个区间。
Vela 把这层函数语义编成硬件需要的表格式。
[TOSA 1.0.1 TABLE](https://www.mlplatform.org/tosa/tosa_spec_1_0_1.html#_table)。

对有符号输入码 `q`，可用下面的式子理解 TOSA 插值：

$$
i=\lfloor(q+32768)/128\rfloor,\quad r=(q+32768)\bmod128,
\quad a=128T_i+(T_{i+1}-T_i)r.
$$

`a` 是保留 7 位小数的 INT32 中间值。后续 RESCALE 再把它还原到所需整数尺度；
因此，核对自定义 LUT 时，应同时核对表值、这个 `128` 因子及后续缩放。
当 `i=511` 时还要读 `T[512]`，这就是第 513 个控制点的用途。

```text
INT8：  量化输入码 ───────────────→ 直接表项

INT16： 输入码 ─→ 区间编号 ─→ 两端信息 / 基值与斜率
                 区间内位置 ────────────→ 插值结果
```

16 位激活的线性量化刻度更细，但非线性函数还受到查表区间密度影响。
这正是后文 RMSNorm 和 Swoosh 两类问题的共同背景。

## 4. 共享尺度：为什么数学等价的图会有不同量化效果

### 4.1 一个大范围张量会吞掉小范围信号

考虑把像素坐标 `[0,320]` 和置信度 `[0,1]` 放进同一个 INT8 输出。
若整体使用约 `320/255 ≈ 1.255` 的刻度，置信度区间连一个完整刻度都不到。

![共享尺度与拆分尺度的整数刻度示意](assets/model_quantization/shared_scale.svg)

图中第一行只放大共享坐标系的 `[0,5]`，下两行展示概率自己的 `[0,1]`。
格点数量做了抽稀，以突出同一信号能占用多少个有效刻度。

这类误差的根因是不同语义的数据竞争同一套整数格点。
增加校准样本会让范围估计更稳定，但共享格点本身仍然粗。

### 4.2 YOLO：归一化与 split 是两种处理方式

本工程普通 Detect exporter 在 concat 前将框除以 image size，并对类别 logits 做 sigmoid。
输出坐标与概率因而处于更接近的数量级；应用侧再按图像尺寸还原坐标。

Hand Pose 工具链采用更直接的拆输出：

![YOLO 按语义拆分输出尺度](assets/model_quantization/yolo_split.png)

既有 packed/split 对照中，packed 的输出 scale 约为 `1.9718`，
split 的 confidence/keypoint-score scale 约为 `0.00377/0.00392`。
同一个 `0.5` 阈值，在前者的量化网格上非常粗糙，在后者有足够分辨率。

分支拆开还可能改变 concat、搬运和生命周期。既有对照中 SRAM 从 687.59 KiB
降为 597.84 KiB，Vela 总周期变化约 -0.73%；数值收益和调度收益应分别解释。

来源：[Detect 图适配](../../scripts/model_export/yolo/utils.py)、
[WSL packed/split 报告](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/pt2pte_toolchain/docs/yolo_pose_packed_split.md)。

### 4.3 Pico-face：拆 Linear，给调制向量独立尺度

![DiT 调制投影拆分](assets/model_quantization/dit_modulation.png)

DiT 的调制层原来一次产生 6 组向量，再切成 scale、bias 和 gate 等分量。
这些分量的分布不同，共享观察范围可能损失小幅度门控信号。

对原始 `Linear(dim,6×dim)`，按输出行分割权重和偏置，
就得到 6 个 `Linear(dim,dim)`。在 FP32 数学上，它等于把同一矩阵的 6 段分别算出；
在量化图上，各输出可以获得自己的尺度。

此外把 `1+s` 中的 `1` 加进对应 Linear 的 bias，减少一次运行时加法。
这种改写同时利用了 **表达式重排** 与 **量化边界设计**。

来源：[Pico-face DiTBlock 与 load_state](../../scripts/py/mlek_tools/pico_face/model.py)。

### 4.4 Zipformer：通道均衡把动态范围转移给权重

![通道均衡的数学关系](assets/model_quantization/channel_equalization.png)

设下一层为 `y=Wx+b`，输入通道尺度差别很大。选择正对角矩阵 `D`：

$$
x'=D^{-1}x,\qquad W'=WD,\qquad W'x'+b=Wx+b.
$$

也就是把输入通道 `c` 除以 `d_c`，把权重第 `c` 列乘以 `d_c`。
网络函数保持不变，激活各通道幅度则更接近。

```text
原来：大通道 ━━━━━━━━━━━━━━━━━━━━   小通道 ━
                       ↓ 共用激活 scale，小通道只有少量刻度
均衡：通道1 ━━━━━   通道2 ━━━━━   通道3 ━━━━━
                       ↓ 由下一层权重补偿，输出关系保持
```

双语 Zipformer 的实现根据真实流式编码结果估计通道 RMS，再设置 `ctc_scale`，
用 `hidden / ctc_scale` 与放大后的投影列相配合。
这把一部分量化压力从 per-tensor 激活迁移到权重，接下来要一起观察权重量化误差。

### 4.5 Zipformer：利用 log-softmax 的平移不变性

![Logits 居中与平移不变性](assets/model_quantization/logits_centering.png)

Softmax 满足：

$$
\operatorname{softmax}(z+c\mathbf1)=\operatorname{softmax}(z).
$$

若 `z=Wx+b` 的每帧整体偏置漂移很大，量化器会为这些共同偏置预留范围，
而真正影响分类的是同一帧不同类别之间的差值。

令 `V` 为词表大小，定义：

$$
\bar w=\frac1V\sum_vW_{v,:},\quad \bar b=\frac1V\sum_vb_v,
\quad W'_{v,:}=W_{v,:}-\bar w,\quad b'_v=b_v-\bar b.
$$

于是 `z'=z-mean_v(z)`，log-softmax 输出保持不变。
这次均值减法预先折进权重与偏置，运行时不用再对整个词表求均值。

通道均衡改变的是投影输入的坐标系，logits 居中消除的是输出的公共偏移。
两者分别处理不同来源的动态范围浪费。

来源：[双语 Zipformer wrapper](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/bilingual/scripts/model_wrapper.py)、
[双语迁移报告](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/docs/bilingual_pipeline_report.md)。

## 5. 算子转写：核心案例与推导

### 5.1 改写发生在哪一层

| 层次 | 典型动作 | 为什么有效 |
|---|---|---|
| 模型表达层，量化前 | clamp_min → ReLU，Swoosh 展开，Linear 拆分 | 让量化器识别算子，并改变观察器的覆盖/共享关系 |
| 导出/量化图层 | 消除死分支、显式补 Q/DQ、固定 shape | 整理整数边界与可编译结构 |
| Arm/TOSA 降低层 | Linear → Conv、非线性 → TABLE、布局传播 | 把高层模块映射到后端基础操作 |
| Vela 层 | 分块、融合、LUT 编码、MemoryCopy、chaining | 调整执行顺序、存储和硬件工作单元 |
| 运行时状态层 | 整数 KV、边界常量前量化 | 消除每次 invoke 外围重复工作 |

一个改写的收益常通过量化和分区放大。例如小小的 `clamp_min` 改成 ReLU，
可以接通整段量化区域，消除大量 CPU 岛及其 Q/DQ。

### 5.2 Conv-BN folding：把标准化吸收到权重里

![Conv-BN 参数折叠](assets/model_quantization/bn_folding.png)

推理时 BatchNorm 使用固定统计量：

$$
\operatorname{BN}(u)=\gamma\frac{u-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,
\qquad u=Wx+b.
$$

令 `a=γ/√(σ²+ε)`，则：

$$
W'=aW,\qquad b'=a(b-\mu)+\beta.
$$

原来的 Conv → BN 变成一个 Conv，减少中间张量与独立运算。
量化器应观察 folding 后的数值范围，因为权重已经乘上各输出通道的系数。

中文 KWS 中，8 个 BN 在 PT2E prepare 阶段折叠。
`training=False` 的 Dropout 被清理；不被最终输出消费的缓存生成分支则由死代码消除删除。
三种变化分别来自参数重写、推理恒等与数据流清理。

### 5.3 Linear 和时序卷积怎样变成二维卷积

![Linear 与时序卷积的后端表达](assets/model_quantization/linear_as_conv.png)

逐帧 Linear 对每个时刻独立计算同一映射：

$$
y_{t,o}=\sum_cW_{o,c}x_{t,c}+b_o.
$$

将 `t` 放在空间或批处理组织中，把 `c` 放在通道维，就能用 1×1 Conv 实现。
KWS 的 TOSA 图中可看到 `[1,198,40] → [198,1,1,40] → Conv2D` 这样的变换。

一维时间卷积则把时间轴映射为二维卷积的某一空间轴，另一空间轴设为 1。
因此 `Conv1D` 的网络语义和 `Conv2D` 的执行名称可以同时成立。

深度卷积与 pointwise 分别负责逐通道时间滤波和跨通道混合；这与 MobileNet 的
空间 depthwise + pointwise 是相同的分解思想。

### 5.4 Zipformer Swoosh：稳定展开，并接通量化覆盖

Swoosh-L/R 可以统一写成：

$$
S(x)=\log(1+e^{x-a})-0.08x-c.
$$

其中 L 的 `a=4,c=0.035`，R 的 `a=1,c≈0.313261687`。
令 `z=x-a`，利用：

$$
\log(1+e^z)=\max(z,0)+\log(1+e^{-|z|}).
$$

得到：

```python
# 公式示意：对应模型量化前的推理表达。
z = x - a
y = relu(z) + log(1 + exp(-abs(z))) - 0.08 * x - c
```

当 `z≥0`，把 `e^z` 提到对数外即可证明；当 `z<0`，右边直接还原。
指数输入始终非正，可避免直接计算大正数指数。

本工程早期的具体障碍是 `clamp_min(z,0)` 对应 overload 未进入所用量化覆盖，
而 `relu(z)` 有覆盖。将内部这一项换成 ReLU 后，完整 Swoosh 的数学表达保留。

![Swoosh 三分支分解](assets/model_quantization/swoosh_decomposition.png)

历史对照中 CPU clamp 从每块 64 次变为 0，delegate 调用从 66 次变为 2 次。
这个例子揭示一条实用原则：**硬件能表达某个数学操作，与量化器是否识别当前图表达，
是两个需要分别检查的条件。**

来源：[Zipformer 等价改写复盘](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/docs/operator_rewrite_report.md)。

### 5.5 Softmax：稳定性、量化范围与基本算子分解

Softmax 对一行分数计算：

$$
m=\max_i z_i,\quad e_i=\exp(z_i-m),\quad
p_i=e_i\left(\sum_je_j\right)^{-1}.
$$

减最大值保留归一化结果，使 `exp` 输入最大为零。
在量化实现中，它还有一个作用：减少整行位置漂移，使指数表的有限范围更有效。

![Softmax 算子拆解](assets/model_quantization/softmax_decomposition.png)

Pico-face 的实现把行求和改写为与全 1 向量的 BMM，得到归约结果，
再 reciprocal 与逐元素乘。它保留了最大值平移，以保护指数表的有效精度。
这是一条为特定后端整理的计算路径。

wav2letter 的 TFLite Softmax 经 Vela 展开为最大值、指数近似、求和、
定点归一化和缩放等步骤；可结合其报告理解整数倒数与移位。
高层都叫 Softmax，具体降低图会随框架、精度和编译版本变化。

另一个重要例子是 attention mask。用 `-10000` 表示被屏蔽位置，在浮点中很常见；
量化观察若覆盖这个值，其他 attention 分数就可能被压在很少几个刻度内。
用有限负值时，可从 `N·exp(-K)` 的量级估计泄漏，再结合任务与实际分数分布选择。
MiniMind 的历史实验包括把 mask 改为 `-30`，其作用与数值代价应连在一起分析。

来源：[Pico-face Attention](../../scripts/py/mlek_tools/pico_face/model.py)、
[wav2letter Softmax 笔记](../reports/wav2letter_network_softmax_notes.md)、
[MiniMind Notion 学习总结](https://app.notion.com/p/41ae7d012ed681b786e5f0295fa1a0ae)。

### 5.6 RMSNorm：先理解敏感性，再理解查表修正

![RMSNorm 算子分解](assets/model_quantization/rmsnorm_decomposition.png)

RMSNorm 的核心是：

$$
t=\frac1d\sum_ix_i^2+\epsilon,\qquad y_i=\gamma_ix_it^{-1/2}.
$$

它可拆成 `平方 → 均值 → 加 epsilon → rsqrt → 乘输入/权重`。
Pico-face 把均值写成与固定 `1/d` 权重的 Linear，使归约使用矩阵运算路径。

令 `f(t)=t^{-1/2}`，有：

$$
f'(t)=-\frac1{2t^{3/2}},\qquad
\frac{\delta f}{f}\approx-\frac{\delta t}{2t}.
$$

这解释了两件事：

1. 同样的绝对输入误差，在 `t` 很小时会产生更大的相对输出误差。
2. LUT 若为了覆盖少量大值而扩大范围，低值区间的插值误差可能显著放大。

对分段线性插值，局部误差与 `|f''(t)|·h²` 同阶，而
`f''(t)=3/(4t^(5/2))`。低值区曲率更大，适合分配更密的采样。

#### 5.6.1 epsilon 的两个含义需要分开

模型 RMSNorm 的 `ε` 是网络计算的一部分。量化 observer 的最小 scale/`eps` 是尺度估计参数。
前者决定如何稳定归一化，后者限制量化刻度能细到什么程度。
模型中很小的常量在整数表示下可能归零，随后影响 rsqrt 的输入。

TinyStories 曾比较增大 epsilon、给均方值设 floor、rsqrt 放 CPU 等方案。
加法 `t+δ` 与 floor `max(t,δ)` 对输入的修改方式不同；两者都需要作为数值近似方案评估。
固定样例中，rsqrt-only CPU 是定位 LUT 误差的重要对照。

#### 5.6.2 MiniMind：把更多 LUT 区间分给低值区

MiniMind 的逐节点 warp 采用分段映射。用 `L` 表示低值区上界、`H` 表示总范围上界，
`α` 表示分给低值区的区间比例，则概念映射为：

$$
w(t)=
\begin{cases}
\alpha t/L,&0\le t\le L,\\
\alpha+(1-\alpha)(t-L)/(H-L),&L<t\le H.
\end{cases}
$$

接着构造新函数表：

$$
v=w(t),\qquad g(v)=f(w^{-1}(v)),\qquad g(w(t))=f(t).
$$

这里 `w⁻¹` 指前述分段映射的反函数。
理想连续计算保持原函数；实际实现对映射、插值和输出量化分别近似。

![RMSNorm 查表输入 warp：给低值区更多采样区间](assets/model_quantization/rsqrt_warp.svg)

当前脚本为 17 个 rsqrt 节点分别生成映射与 513 个控制点。
整数图通过 CLAMP、RESCALE、ADD/SUB 等组合形成映射；新表按反映射计算 rsqrt。
这与单纯修改 rsqrt 输入 scale 的区别在于：**输入坐标改变后，表内容也随之改变**。

源码要点：读取当前 PT2 的输入/输出 qparams；将低/高区间转为整数边界；
为两段编码乘数/移位；生成新 TABLE；重新执行 Vela。
重建表时同时使用节点自己的输出 scale 和 zero-point，以保持后续张量解释。

来源：[MiniMind warp 实现](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/minimind/mlek_minimind2/scripts/pipeline/42_warp_tosa_ctx128_per_node.py)、
[TinyStories 精度排查](../../source/app/use_case/tinystories/docs/TinyStories_U85_Precision_Master_Report.md)。

### 5.7 Patchify、Unpatchify：把数据重排交给熟悉的计算形式

![Patchify 与卷积改写](assets/model_quantization/patchify_rewrite.png)

Pico-face 的 patchify 对每个 patch 展平后执行同一 Linear。
当 patch 的元素排列与卷积核排列对应时，把 Linear 权重 reshape 成卷积核，
再令 stride 等于 patch 大小，即可得到同样的 patch 投影。

Unpatchify 使用保留的输出 Linear，再接固定 0/1 权重的 ConvTranspose2D，
把各 patch 元素散布回空间位置。这些权重执行确定性重排。

类似地，ReLU² 可以写成 `h=relu(x); y=h*h`，绕开通用 pow 的函数表路径。
这些例子说明，改写既可以围绕算术，也可以围绕布局和后端的算子模式。

来源：[Pico-face DiTStep](../../scripts/py/mlek_tools/pico_face/model.py)。

### 5.8 ReLU、clamp 与显式量化边界

ReLU 在输入输出共用量化参数时可写为：

$$
q_y=\max(q_x,z).
$$

如果输出范围只含非负数，零点可能位于码域最小值，便于 Conv+ReLU 融合。
多分支 concat 的共享参数有时改变零点位置，使某些融合模式无法匹配。

二维码转换中存在两类具体处理：在模型表达层把 ReLU 写成等价 clamp，
以及对已校准图在 Conv 与 ReLU 之间补显式 Q/DQ，复用后 ReLU 的 qparams。
零可精确表示且使用同一组参数时，先舍入再在零处截断，与截断后的整数结果相容。

Zipformer 用 ReLU 代替 clamp_min，二维码某条路径又用 clamp 表达 ReLU，
两者指向同一个原则：**选择当前量化器、共享规则与后端融合都能正确承接的图表示。**

来源：[二维码边界 pass](../../scripts/model_export/qrcode/pte_passes.py)、
[转换说明](yolov8_model_export.md)。

### 5.9 Transpose、Reshape、Pad 为什么有时会变成拷贝

Reshape 若只改变解释方式，可以不移动数据；若执行布局、stride 或访问顺序不相容，
则需要搬运。Transpose 也可能由后续卷积的读写布局承接，或者需要显式转换。

中文 KWS 的具体链路是：原 2 个 Transpose → 2 个 Permute；Conv/Linear 降低又引入布局转换，
达到 22 个 Permute；传播、配对抵消后变为 0，最终保留 14 个 TOSA Reshape。
因果 Pad 则形成“复制主体 + 填充左侧量化零值”的 MemoryCopy。

因此，评估算子成本需要沿变换阶段追踪：模型节点数、TOSA 节点数、调度 pass 数、
硬件命令数各自描述不同层次。

来源：[KWS 算子逐阶段追踪](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/kws_zh_export/reports/pte_comparison/OPERATOR_CONVERSION.md)。

## 6. 状态和边界：把逐次转换变成整数直通

### 6.1 流式模型的计算还包含历史状态

Zipformer 的 75 路输入包括特征、73 路缓存和计数器。
LLM 则在逐 token 调用之间保留 KV。下一次推理必须延续这些状态。

若 NPU 内部用整数状态，而 PTE 边界用浮点，调用间会出现：

![浮点状态边界的整份转换](assets/model_quantization/state_float.png)

状态规模随层数、通道和上下文增长。这些重复工作可以大于单个 token 的新增信息量。

### 6.2 整数持久化的数学条件

同一状态边界满足 dtype、shape、布局、scale、zero-point 及码域对应时：

$$
Q_{s,z}(DQ_{s,z}(q))\approx q.
$$

若输出允许 `-32768`，输入量化范围却是 `[-32767,32767]`，
往返还隐含了一次 clamp；整数直通时应保留这一数值规则。
若两侧尺度不同，则应计算整数重缩放，不能简单复用原始字节。

![整数持久状态直通](assets/model_quantization/state_integer.png)

TinyStories 和 MiniMind 采用 INT16 KV；中文 Zipformer 有 INT8 状态边界优化，
双语 Zipformer 则采用 INT16 状态。不同项目共用的是这个表示一致性的原理。

### 6.3 常量前量化：把重复计算移到导出阶段

MiniMind 的外围图曾逐步重复执行：固定向量量化、位置表整表反量化、取当前行、再量化。
这些输入中的固定部分可以在导出阶段预先计算，运行时直接读取整数常量或当前行。

这属于常量折叠与循环不变量外提。它减少 CPU 边界工作，
并可能增加少量保存下来的常量体积。实现上还需更新 PTE 张量和指令关系。

来源：[MiniMind Notion 学习总结](https://app.notion.com/p/41ae7d012ed681b786e5f0295fa1a0ae)、
[WSL 主线复现](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/minimind/mlek_minimind2/docs/reproduction.md)、
[TinyStories Notion 部署记录](https://app.notion.com/p/414e7d012ed681c4a993f42fb4812f92)。

## 7. 量化策略与评估

### 7.1 W8A8、W8A16、W4A8 的选择

| 路线 | 主要解决的问题 | 优先观察的指标 | 本次案例 |
|---|---|---|---|
| W8A8 | 平衡体积、激活内存和计算 | 饱和率、任务指标、输出语义 | MobileNet、KWS、wav2letter、YOLO、英文 Conformer |
| W8A16 | 激活细节、宽动态范围、状态误差 | 非线性误差、scratch、访存、生成分叉 | 双语 Zipformer、LLM、Pico-face DiT |
| W4A8 | 减少权重存储和带宽 | 每层权重误差、敏感层、实际编码体积 | YOLO 在研 |
| 分模块混合精度 | 让精度成本集中在敏感部分 | 模块间尺度、边界成本 | Pico-face DiT A16W8 + decoder A8W8 |
| 部分委托/浮点对照 | 隔离敏感算子与误差来源 | 首次偏差节点、CPU/NPU 边界 | LLM linear-only、rsqrt-only CPU |

Pico-face 说明精度可以按 method 分配；TinyStories 说明 Embedding 可以有独立存储策略。
优先按误差来源决定精度，而不是统一提高整份模型的位宽。

### 7.2 校准、PTQ、QAT、RTN 与 GPTQ：简要关系

- **PTQ**：用已有权重及代表性输入确定量化参数。
- **QAT**：训练中模拟量化，使权重适应离散表示；Pico-face 使用的 DiT 权重来自含 QAT 的资产。
- **RTN**：按尺度直接舍入权重；逐行尺度能缓解行间差异。
- **GPTQ**：借助输入二阶信息，补偿权重量化对输出的影响。

对 Linear，权重误差 `ΔW` 导致 `ΔY=ΔWX`。
若用 `H=XXᵀ` 描述输入协方差，输出平方误差与
`tr(ΔW H ΔWᵀ)` 相关。GPTQ 的价值在于它考虑输入方向的重要程度，
而 RTN 主要围绕权重本身的格点距离。

MiniMind 的 A16W8 GPTQ 对照固定既有激活尺度，只替换 56 个 Linear 的权重与行尺度，
使权重策略成为可单独观察的变量。60 条冻结样本中，逐位置 Top-1 从 84.97% 到 86.39%，
平均 logit 误差下降；自由生成共同前缀总数却从 433 到 414。
这反映出“同一输入的局部预测”和“连续自主选择后的轨迹”有不同评价目标。

来源：[MiniMind 阶段总结](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/minimind/mlek_minimind2/docs/stage-summary.md)。
上面的误差目标为线性层分析推导。

### 7.3 不同任务怎样选校准数据与验证指标

| 任务 | 校准重点 | 验证重点 |
|---|---|---|
| 分类/检测 | 部署预处理、物体尺度、背景、光照 | accuracy/mAP；坐标和分数分别看 |
| KWS | 静音、背景、正样本、PCM/Fbank 幅度 | 漏唤醒、误唤醒、事件时间 |
| ASR | 语言、长度、说话人、真实流式缓存 | CER/WER、跨块 CTC、状态对齐 |
| LLM | prompt、位置、上下文、KV 轨迹 | logits、teacher forcing、自由生成、可判分任务 |
| 扩散生成 | seed、时间步、类别、采样轨迹 | 中间 latent、最终图像、固定轨迹一致性 |

LLM 采用 teacher forcing，让各版本沿相同 token 序列运行，便于定位误差。
自由生成则观察误差经过选词后如何改变后续输入。
对扩散模型，真实采样轨迹提供各时间步的 latent 分布，比独立随机张量更贴近运行过程。

### 7.4 YOLO W4A8：在研专题与记录模板

当前预留这一节承接 W4A8 实验。基线采用既有 W8A8，保留同一 checkpoint、
输入预处理、输出形式、校准清单和验证集。

本地 `get_symmetric_a8w4_quantization_config()` 默认 `is_qat=True`，
调用时应显式选择本轮 PTQ/QAT 路线；其权重码域为 `[-7,7]`。
具体实现位置见
[Arm 量化配置](../../dependencies/executorch/backends/arm/quantizer/arm_quantizer.py)。

| 对照项 | W8A8 基线 | W4A8 候选 | W4A8 + 敏感层 W8 |
|---|---|---|---|
| 权重策略 | 待登记所选模型 | 在研 | 预留 |
| 全集 mAP / Pose 指标 | 待登记 | 待测 | 待测 |
| 各层误差与敏感层 | 待登记 | 待测 | 待测 |
| 有效码域 / TOSA dtype | 待登记 | 待核对 | 待核对 |
| 编码权重、PTE 大小 | 待登记 | 待测 | 待测 |
| scratch / planned arena | 待登记 | 待测 | 待测 |
| NPU 委托与实际延迟 | 待登记 | 待测 | 待测 |

建议首先检查第一层、depthwise 和最终预测头的误差，观察哪些层适合保留 W8。
YOLO 已有的 split/坐标归一化继续保留，避免输出尺度损失掩盖 W4 权重实验结果。

## 8. 常见问题：从现象追到计算机制

### 8.1 主机量化正常，NPU 输出异常：先固定同一输入

![同一输入下的逐层误差定位](assets/model_quantization/validation_layers.png)

同一输入包括状态和位置。LLM 首次选词分歧后，后续输入会不同；
流式 ASR 的历史缓存也会传播误差，所以首先比较首个异常 chunk/token。

### 8.2 双语 Zipformer：单表各自正确，组合后失败

![LUT 加载与使用的生命周期](assets/model_quantization/lut_schedule.png)

现有排查从完整模型 dump 缩到 108 算子的 embed_conv，再缩到单个 Swoosh：
exp-only、log-only、线性部分分别正确，组合后非线性项消失。

命令流中，两个 INT16 LUT 都使用 `lutram@0x0`：后一张 log 表覆盖了尚未被使用的 exp 表。
因此问题发生在表的生命周期与调度，而非单个函数的数学公式。

```text
异常次序： DMA(exp 表) → DMA(log 表，覆盖相同位置) → 执行 exp
修正次序： DMA(exp 表) → 执行/等待完成 → DMA(log 表) → 执行
```

该工程的 Vela/Regor 5.2.0 路线使用 `--disable-chaining`，并以 COP1 审计检查冲突。
报告中全模型冲突从 64 处变为 0；随后完成留出音频与混合语言的 FVP/FPGA 验证。

这个案例把“非线性查表精度”和“查表资源被错误覆盖”区分开来：
前者关注表内容与采样，后者关注表的地址、加载和使用顺序。

来源：[Notion 双语 Zipformer 排查报告](https://app.notion.com/p/423e7d012ed681719a2cfab69e03869b)、
[本地完整复盘](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/docs/bilingual_fvp_debugging_and_fix.md)。

### 8.3 SELECT：布尔输出观测改变了内部掩码表示

SELECT 可以按位实现：

$$
y=(a\mathbin{\&}m)\mathbin{|}(b\mathbin{\&}\sim m).
$$

这里真掩码必须覆盖各数据位，例如 8 位全 1 `0xFF`。
外部接口常用的布尔值 `0x01` 若直接进入这个公式，只选择最低位。

中文 Zipformer 的诊断图暴露过一个特定问题：同一 Bool8 张量既导出为图输出，
又被内部 SELECT 消费；0/1 输出转换未正确隔离内部读者，于是掩码变成 `0x01`。
这也解释了为什么加入中间观测输出后，可能出现原图没有的异常。

处理思路是保留内部布尔语义、分离对外表示，并用最小图比较“是否导出 mask”两种情况。
该问题与 §8.2 的双语 INT16 LUT 故障具有不同触发条件。

来源：[SELECT 修订报告](../reports/asr_zh_devrecord/asr_zh_select_issue_20261110.md)。

### 8.4 SRAM 只超几 KiB：预算还会影响调度方案

![部署内存的统计组成与峰值口径](assets/model_quantization/memory_accounting.png)

Vela 根据预算选择分块、缓存、生命周期和地址分配。
改变预算可能让编译器选择另一套方案，因此“预算增加多少”与“最终占用减少多少”
不存在简单线性关系。

Dedicated 通常把普通 arena/scratch 放在外部存储，另分配 fast SRAM；
Shared 则让 arena/cache 在共享 SRAM 映射下调度。
中文 KWS 的板端 EXT 总线错误来自接口与地址区域错配，修复普通 scratch 地址后，
才同时统一了编译 cache 预算与固件 cache 配置。

来源：[KWS Dedicated 修复](../use_cases/kws_zh_dedicated256.md)、
[Vela 内存模式说明](https://arm-software.github.io/CMSIS-Ethos-U/main/vela/index.html)。

### 8.5 中间产物缓存：缓存什么，必须连同什么一起固定

量化图可以用于重新扫描 Vela 配置，减少重复校准；TOSA 缓存能减少 lowering。
缓存越靠后，包含的布局、输入顺序和编译假设越多。

中文 ASR 曾出现缓存 TOSA 的第一个参数为 INT32 counter，而新分区 delegate
第一个参数为 INT8 feature 的错配。对应链路随后禁用直接 TOSA 缓存捷径，
增加运行时 delegate 参数与 Vela 元数据的宽度/容量核对。

适合复用的缓存应绑定图语义、qparams、输入输出顺序、预处理 pass 和工具版本。
运行多个 memory-mode 候选时，对量化图使用独立副本，可避免前一轮编译的原地修改影响下一轮。

来源：[中文 ASR 当前说明](../use_cases/asr_zh.md)、
[公共导出策略说明](yolov8_model_export.md)。

## 9. 九个模型的简要索引

| 模型 | 部署路线与最值得保留的经验 | 资料入口 |
|---|---|---|
| MobileNet | 猫狗训练 → PT2E；CMSIS-NN CPU 与 Ethos-U 对照；普通 CNN 部署基线 | [WSL 工程](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/cat_dog_torch/README.md) |
| YOLO | TFLite/PTE 双链；图内解码、raw heads、split 的取舍；尺度隔离；W4A8 在研 | [导出说明](yolov8_model_export.md) |
| 中文 KWS | DS-TCN；Fbank 对齐、BN folding、布局传播、逐帧输出；Shared/Dedicated | [用例说明](../use_cases/kws_zh.md) |
| wav2letter | 已有 INT8 TFLite → Vela/TFLM；MFCC、时间卷积、定点 Softmax | [Notion 总结](https://app.notion.com/p/405e7d012ed681cfbd24cb4e0da53bcd) |
| Conformer | 英文 PT2E INT8/PTE；Attention 与归一化降低；中文迁移是独立训练分支 | [Notion 总结](https://app.notion.com/p/40de7d012ed681d8bff4f1dfa707a4f3) |
| Zipformer | 中文 W8A8 → 双语 W8A16；Swoosh、通道均衡、整数状态、LUT 调度 | [Notion 双语排查](https://app.notion.com/p/423e7d012ed681719a2cfab69e03869b) |
| TinyStories | Linear-only → 单主体 delegate；INT8 Embedding、INT16 KV、RMSNorm/floor | [Notion 部署记录](https://app.notion.com/p/414e7d012ed681c4a993f42fb4812f92) |
| Pico-face | DiT A16W8 + decoder A8W8；Attention/归约改写、轨迹校准、采样循环 | [用例说明](../use_cases/pico_face.md) |
| MiniMind | HF 权重适配 → A16W8；逐节点 rsqrt warp、INT16 KV、边界折叠、GPTQ 候选 | [Notion 总结](https://app.notion.com/p/41ae7d012ed681b786e5f0295fa1a0ae) |

## 10. 资料索引

### 10.1 外部原理资料

- [Arm Ethos-U85 Technical Overview，Issue 03，§2.4–2.6](https://documentation-service.arm.com/static/67b5b9e6fdbd9d54ee93e7d0)：权重解码、MAC、AO、LUT 和 chaining。
- [Arm U85 产品规格](https://support.arm.com/compute-ip/ethos-u85)：位宽与硬件配置入口。
- [Vela 官方说明](https://arm-software.github.io/CMSIS-Ethos-U/main/vela/index.html)：转换、调度、striping、cascading、内存模式。
- [ExecuTorch Ethos-U 量化](https://docs.pytorch.org/executorch/stable/backends/arm-ethos-u/arm-ethos-u-quantization.html)：PT2E 与支持的量化路线。
- [U85 后端算子支持表](https://docs.pytorch.org/executorch/1.6/backends/arm-ethos-u/U85_op_support.html)：按精度核对算子与测试覆盖。
- [LiteRT INT8 规范](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec)：零点、粒度和算子约束。
- [TOSA 1.0.1](https://www.mlplatform.org/tosa/tosa_spec_1_0_1.html)：整数操作、RESCALE 和 TABLE 语义。

### 10.2 实现与专题补充

- [KWS 原始操作到 TOSA/Vela 的逐阶段追踪](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/kws_zh_export/reports/pte_comparison/OPERATOR_CONVERSION.md)。
- [Zipformer 算子等价改写](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/docs/operator_rewrite_report.md)。
- [Zipformer 双语迁移、均衡与量化](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/zipformer/docs/bilingual_pipeline_report.md)。
- [MiniMind RTN/GPTQ 阶段总结](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/minimind/mlek_minimind2/docs/stage-summary.md)。
- [MiniMind 完整转换主线](//wsl.localhost/Ubuntu-24.04/home/mokuroo/documents/python/minimind/mlek_minimind2/docs/reproduction.md)。
- [Pico-face 模型转写实现](../../scripts/py/mlek_tools/pico_face/model.py)。
- [Conformer 本地学习报告](../reports/conformer_learning_report_20261028/README.md)。
- [TinyStories 工程报告](../../source/app/use_case/tinystories/docs/TinyStories_U85_Engineering_Report.md)。

## 11. 验证边界、版本差异与待补工作

本章统一说明正文结论的范围，便于正文集中讨论原理。

### 11.1 资料与研究范围

本稿读取了 MLEK、指定 WSL 工程中的关键实现和报告，以及 Notion 的 TinyStories、
MiniMind、Zipformer、二维码等页面。Notion 新记录补足了早期本地报告之后的部署进展。
本轮编写未重新训练、量化、编译模型，也未重跑 FVP/FPGA。
数值比较来自标注的既有实验。

数学公式、手算例子和概念图用于解释机制；图中的缓冲连接是简化数据流。
流程、组成与算子分解均使用静态图片，新增图提供 PNG 与 SVG 两种格式。
PNG 直接嵌入正文，SVG 可独立打开和放大；公式需要支持 LaTeX 数学渲染。
图中的范围分配例子用于说明原理。
源码和 WSL 链接面向当前工作站；迁移文档时可将本地地址替换为仓库或云文档链接。

### 11.2 版本差异与适用条件

- 本地多条主线使用 ExecuTorch 1.5.1、Vela/Regor 5.2.0；公开 stable/1.6 文档用于解释和查阅，
  具体 helper、算子支持与默认参数以选定本地环境为准。
- §3 的累加和周期说明依据本地 5.2.0 源码。`Acc48` 选择有算子条件，
  不应概括成所有 INT16 操作都使用同一种累加路径。
- 本轮没有取得 RTL 乘法器内部拆位结构的完整证据。A16 的周期解释采用公开编译器模型，
  不假定每个 16 位乘法在电路中必定被拆成固定数量的 8 位乘法。
- W4 数值量化、4-bit 打包/字典索引和 MAC 吞吐各自独立。W4A8 不直接推出算力翻倍；
  2:4 结构化稀疏是另一种机制。YOLO W4A8 的实际编码和部署收益留待实验填入。
- Swoosh、BN folding、logits 居中等公式的等价性针对相应推理数学条件。
  浮点顺序、舍入、饱和、非有限值和量化边界仍可能造成数值差异。
- RMSNorm floor、有限 attention mask、LUT warp 的离散实现均需要任务质量验证。
  Pico-face 用矩阵运算替代归约的选择针对其后端路径，不能推广成所有 U85 REDUCE_SUM 都不可用。
- SELECT Bool8 问题有“同一 mask 既输出又内部消费”的触发条件；
  不把它写成正式完整中文模型的普遍故障。双语 LUT 覆盖问题另有命令流证据与修复记录。

### 11.3 实验结果怎样理解

- 主机 PT2 衡量量化图，TOSA 参考衡量降低后的整数图，FVP/FPGA 衡量编译执行；
  “成功导出”“PTE 可解析”“delegate 数减少”分别验证不同条件。
- Vela 周期为静态估算；FVP fast 用于功能和数值检查。实板性能应绑定同一模型、
  cache、TA、时钟、固件和计时口径。主频线性外推还依赖带宽与等待是否同步变化。
- W4、W8、A16 描述指定操作的精度；模型还可包含 INT32 计数、宽累加、
  CPU Embedding、浮点 logits 等。不能按名字推断所有张量类型。
- LLM 的 Top-1 一致与共同前缀衡量对参考的复现程度；回答质量需参考答案或任务评分。
  少量 prompt 通过不等于一般生成能力保持，校准样本表现也不等于独立测试精度。
- 模型文件、planned arena、scratch 和配置池容量分别统计；已包含在 arena 的 KV
  不再另加。源框架共享权重在 CPU/NPU 不同编码下可能产生多份部署表示。

### 11.4 当前仍需补充的材料

| 项目 | 待补内容 |
|---|---|
| YOLO W4A8 | 选定模型、PTQ/QAT 路线、敏感层、INT4 降低与编码证据、任务精度、实板性能 |
| TinyStories | floor/ctx128 候选与历史 FPGA 性能基线分别登记；早期“仅导出”状态已被后续部署记录补充 |
| MiniMind GPTQ | release 与候选分开；RTN/GPTQ 候选各自 PTE 对自己的 PT2 做统一输入回归 |
| wav2letter | 当前资料以已有 INT8 TFLite 及部署分析为主；原始训练与量化配方需要进一步追溯 |
| MobileNet | TFLite 与 PTE、CPU/NPU 的版本对应关系及最终板端产物，可按后续需要补齐 |
| 各模型质量 | 将小样本数值验证与独立任务级测试分别登记，保留数据集规模和模型哈希 |

后续增补优先进入相应原理章节及案例来源，不再重复扩写每个模型的完整工程履历。
