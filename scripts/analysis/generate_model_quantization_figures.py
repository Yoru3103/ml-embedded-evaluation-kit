# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Generate static PNG/SVG teaching diagrams for the Chinese quantization guide."""

from html import escape
from pathlib import Path
import math
import re

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/sections/assets/model_quantization"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")
COLORS = {
    "blue": ("#e0f2fe", "#0369a1"),
    "teal": ("#ccfbf1", "#0f766e"),
    "amber": ("#fef3c7", "#92400e"),
    "purple": ("#ede9fe", "#6d28d9"),
    "gray": ("#f1f5f9", "#475569"),
}


class Figure:
    """Draw matching vector and raster primitives with measured text bounds."""

    def __init__(self, name: str, title: str, subtitle: str, height: int = 620):
        """Initialize an illustration and its heading."""
        self.name = name
        self.width = 1500
        self.height = height
        self.image = Image.new("RGB", (self.width, height), "#f8fafc")
        self.draw = ImageDraw.Draw(self.image)
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="{height}" '
            f'viewBox="0 0 1500 {height}" role="img">',
            '<!-- SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its '
            'affiliates &lt;open-source-office@arm.com&gt; -->',
            '<!-- SPDX-License-Identifier: Apache-2.0 -->',
            f'<title>{escape(title)}</title>',
            f'<rect width="1500" height="{height}" fill="#f8fafc"/>',
        ]
        self.text((42, 27), title, 33, ("#0f172a", True))
        self.text((42, 82), subtitle, 22, ("#475569", False))

    def text(self, position: tuple[float, float], value: str, size: int = 24,
             style: tuple[str, bool] = ("#0f172a", False)):
        """Draw text and reject canvas overflow."""
        x, y = position
        color, bold = style
        font = ImageFont.truetype(str(BOLD if bold else FONT), size)
        for line in value.split("\n"):
            bounds = self.draw.textbbox((x, y), line, font=font)
            if bounds[2] > self.width - 15 or bounds[3] > self.height - 10:
                raise ValueError(f"Text outside {self.name}: {line}")
            self.draw.text((x, y), line, font=font, fill=color)
            self.parts.append(
                f'<text x="{x}" y="{y + size}" font-family="Microsoft YaHei, sans-serif" '
                f'font-size="{size}" fill="{color}" '
                f'font-weight="{700 if bold else 400}">{escape(line)}</text>'
            )
            y += size * 1.55

    def rect(self, bounds: tuple[float, float, float, float],
             fill: str, outline: str = "#cbd5e1"):
        """Draw a rounded rectangle."""
        x, y, width, height = bounds
        self.draw.rounded_rectangle((x, y, x + width, y + height), radius=12,
                                    fill=fill, outline=outline, width=2)
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="12" fill="{fill}" stroke="{outline}" stroke-width="2"/>'
        )

    def card(self, bounds: tuple[float, float, float, float],
             title: str, body: str = "", color: str = "blue"):
        """Draw a card with manually wrapped, width-checked text."""
        x, y, width, height = bounds
        fill, ink = COLORS[color]
        for value, size in ((title, 25), (body, 22)):
            font = ImageFont.truetype(str(BOLD if size == 25 else FONT), size)
            if any(self.draw.textlength(line, font=font) > width - 28
                   for line in value.split("\n")):
                raise ValueError(f"Card text too wide in {self.name}: {value}")
        line_count = len(title.split("\n"))
        if 18 + line_count * 38 + (len(body.split("\n")) * 34 if body else 0) > height:
            raise ValueError(f"Card text too tall in {self.name}: {title}")
        self.rect((x, y, width, height), fill, ink)
        self.text((x + 14, y + 14), title, 25, (ink, True))
        if body:
            self.text((x + 14, y + 21 + line_count * 38), body, 22, ("#0f172a", False))

    def arrow(self, points: list[tuple[float, float]], color: str = "#64748b"):
        """Draw a directed polyline between explicitly chosen ports."""
        self.draw.line(points, fill=color, width=3)
        coords = " ".join(f"{x},{y}" for x, y in points)
        self.parts.append(f'<polyline points="{coords}" fill="none" '
                          f'stroke="{color}" stroke-width="3"/>')
        (ax, ay), (bx, by) = points[-2:]
        angle = math.atan2(by - ay, bx - ax)
        triangle = [(bx, by)] + [
            (bx - 13 * math.cos(angle + offset), by - 13 * math.sin(angle + offset))
            for offset in (-0.45, 0.45)
        ]
        self.draw.polygon(triangle, fill=color)
        coords = " ".join(f"{x},{y}" for x, y in triangle)
        self.parts.append(f'<polygon points="{coords}" fill="{color}"/>')

    def note(self, value: str):
        """Draw the figure's teaching takeaway."""
        self.rect((42, self.height - 88, 1416, 58), "#e2e8f0")
        self.text((60, self.height - 76), value, 22, ("#0f172a", False))

    def save(self):
        """Write static images and retain the raster for visual review."""
        OUTPUT.mkdir(parents=True, exist_ok=True)
        self.image.save(OUTPUT / f"{self.name}.png")
        (OUTPUT / f"{self.name}.svg").write_text(
            "\n".join(self.parts + ["</svg>"]), encoding="utf-8")


def flow(name: str, title: str, subtitle: str, stages: list[tuple[str, str]],
         note: str):
    """Generate a horizontal calculation or transformation pipeline."""
    fig = Figure(name, title, subtitle, 460)
    count = len(stages)
    gap = 42
    width = (1416 - gap * (count - 1)) / count
    for index, (label, body) in enumerate(stages):
        x = 42 + index * (width + gap)
        fig.card((x, 167, width, 150), label, body,
                 "blue" if index % 2 == 0 else "teal")
        if index:
            fig.arrow([(x - gap, 241), (x - 5, 241)])
    fig.note(note)
    fig.save()


def branches(name: str, heading: tuple[str, str], source: tuple[str, str],
             targets: list[tuple[str, str]], note: str):
    """Generate a fan-out diagram with aligned target cards."""
    title, subtitle = heading
    height = max(660, 250 + len(targets) * 133)
    fig = Figure(name, title, subtitle, height)
    center = (150 + (len(targets) - 1) * 133 + 205) / 2
    fig.card((65, center - 65, 335, 130), *source)
    for index, (label, body) in enumerate(targets):
        y = 150 + index * 133
        fig.arrow([(400, center), (535, center), (535, y + 55), (620, y + 55)])
        fig.card((625, y, 790, 110), label, body,
                 ["teal", "blue", "purple", "amber"][index % 4])
    fig.note(note)
    fig.save()


def pipeline():
    """Show the TFLM and ExecuTorch deployment routes in separate lanes."""
    fig = Figure("deployment_routes", "部署链：前端不同，最终都生成 U85 的整数执行任务",
                 "从模型表达、量化图到硬件命令；两条路线分别保留自己的运行时结构。", 650)
    fig.card((42, 150, 1416, 90), "共同起点：浮点网络 → 模型适配与等价改写", color="gray")
    rows = [
        (290, [("TF / LiteRT", "模型转换"), ("TFLite INT8", "校准与整数图"),
               ("Vela", "分块与命令流"), ("TFLM", "NPU 自定义算子\n+ CPU 算子")]),
        (450, [("torch.export", "ATen 导出图"), ("PT2E", "观察器 / Q-DQ"),
               ("Arm + Vela", "Edge → TOSA\n→ 编码与调度"), ("PTE", "delegate + CPU\n+ 持久状态")]),
    ]
    for y, cards in rows:
        for index, (title, body) in enumerate(cards):
            x = 42 + index * 365
            fig.card((x, y, 320, 125), title, body, "blue" if y == 290 else "teal")
            if index:
                fig.arrow([(x - 45, y + 60), (x - 5, y + 60)])
    fig.save()


def hardware():
    """Show U85 functional components and data directions."""
    fig = Figure("u85_components", "U85 组成：乘加、重缩放与非线性由不同单元承接",
                 "简化功能数据流；颜色区分存储、计算和输出处理，不表示芯片的物理位置。", 790)
    fig.card((42, 145, 330, 115), "CPU / 控制", "提交并调度命令流", "gray")
    fig.card((42, 365, 330, 145), "SRAM / DDR + DMA", "激活、编码权重\n命令与量化参数", "gray")
    fig.arrow([(207, 260), (207, 360)])
    for y, label, body in [(160, "权重解码 WD", "编码权重 → MAC 权重"),
                            (365, "输入缓冲 AI", "输入激活 / 工作块")]:
        fig.card((450, y, 360, 120), label, body)
        fig.arrow([(372, 420), (415, 420), (415, y + 60), (445, y + 60)])
        fig.arrow([(810, y + 60), (850, y + 60), (850, 327), (895, 327)])
    fig.card((900, 265, 540, 130), "DPU / MAC → 宽累加缓冲", "卷积、点积、部分归约", "teal")
    fig.arrow([(1170, 395), (1170, 450)])
    fig.card((900, 455, 540, 125), "输出处理 AO", "bias / 乘数 / 移位 / 逐元素运算", "purple")
    fig.card((450, 555, 360, 110), "LUTRAM", "非线性函数表", "amber")
    fig.arrow([(810, 610), (855, 610), (855, 520), (895, 520)])
    fig.arrow([(1170, 580), (1170, 670), (207, 670), (207, 515)])
    fig.text((430, 675), "AO 输出写回，或经 chaining 缓冲供后续操作使用", 20, ("#0f172a", False))
    fig.note("性能同时取决于计算、解码、AO、缓冲与外部存储；优化时需要找到当前瓶颈。")
    fig.save()


def compare(name: str, heading: tuple[str, str], left: tuple[str, str],
            right: tuple[str, str], note: str):
    """Generate a before/after or side-by-side conceptual comparison."""
    title, subtitle = heading
    fig = Figure(name, title, subtitle, 525)
    fig.card((42, 165, 650, 220), *left, "amber")
    fig.card((808, 165, 650, 220), *right, "teal")
    fig.arrow([(705, 270), (795, 270)])
    fig.note(note)
    fig.save()


def swoosh():
    """Decompose Swoosh into three additive branches."""
    fig = Figure("swoosh_decomposition", "Swoosh：稳定展开后，仍然保留完整激活函数",
                 "z = x − a；替换的是内部零下界截断的表达，完整函数包含三条分支。", 650)
    fig.card((42, 270, 205, 120), "输入 x", "z = x − a")
    paths = [(150, "ReLU(z)", "正半轴项", "blue"),
             (310, "log(1 + exp(−abs(z)))", "两段非线性 / TABLE", "amber"),
             (470, "−0.08x − c", "线性补偿项", "purple")]
    for y, title, body, color in paths:
        fig.arrow([(247, 330), (310, 330), (310, y + 55), (370, y + 55)])
        fig.card((375, y, 650, 110), title, body, color)
        fig.arrow([(1025, y + 55), (1090, y + 55), (1090, 330), (1170, 330)])
    fig.card((1175, 270, 280, 120), "分支相加", "Swoosh 输出", "teal")
    fig.save()


def softmax():
    """Show Softmax's reduction and pointwise branches."""
    fig = Figure("softmax_decomposition", "Softmax：减最大值 → 指数 → 归一化",
                 "减去公共最大值保持归一化结果，同时让 exp 的有效范围更集中。", 620)
    stages = [(42, "行分数 z", "原始 scores"), (335, "减最大值", "z − max(z)"),
              (628, "指数近似", "e = exp(z − max)"), (1135, "逐元素乘", "p = e × reciprocal")]
    for x, title, body in stages:
        fig.card((x, 180, 270, 130), title, body, "teal")
    for a, b in [(312, 330), (605, 623)]:
        fig.arrow([(a, 245), (b, 245)])
    fig.arrow([(898, 245), (1130, 245)])
    fig.card((600, 385, 350, 115), "行求和", "s = sum(e)", "blue")
    fig.card((1030, 385, 375, 115), "倒数", "reciprocal = 1 / s", "purple")
    fig.arrow([(770, 310), (770, 380)])
    fig.arrow([(950, 440), (1025, 440)])
    fig.arrow([(1265, 385), (1265, 315)])
    fig.note("后端可用归约或矩阵运算承接求和；指数与倒数的整数近似需连同量化尺度一起看。")
    fig.save()


def validation():
    """Compare execution layers under identical features, tokens and state."""
    fig = Figure("validation_layers", "逐层对照：固定同一输入，找到首次新增误差",
                 "输入包括特征/token、位置与历史状态；每一对比较回答不同问题。", 630)
    fig.card((42, 145, 1416, 90), "共同输入：特征 / token + position + 完整状态", color="gray")
    labels = [("FP32", "模型函数"), ("主机量化 PT2", "Q/DQ 数值参考"),
              ("TOSA 参考", "整数降低与 TABLE"), ("FVP / FPGA", "编译后的执行")]
    for index, (title, body) in enumerate(labels):
        x = 42 + index * 365
        fig.arrow([(x + 155, 235), (x + 155, 285)])
        fig.card((x, 290, 320, 120), title, body)
    for x, title, body in [(42, "FP32 vs PT2", "量化误差"), (530, "PT2 vs TOSA", "整数降低 / 非线性近似"),
                            (1018, "TOSA vs 设备", "调度、地址与硬件执行")]:
        fig.card((x, 450, 440, 115), title, body, "teal")
    fig.save()


def tensor_examples():
    """Show concrete weight partitions and patch element correspondence."""
    fig = Figure("dit_modulation", "DiT 调制：按输出行切开同一个权重矩阵",
                 "六组权重仍读取同一输入 x；每组输出可以拥有自己的激活量化尺度。", 790)
    fig.card((42, 350, 245, 130), "共同输入 x", "最后一维 dim")
    fig.text((355, 120), "W: [6·dim, dim] + b", 24, ("#0f172a", True))
    labels = ["scale 1", "bias 1", "gate 1", "scale 2", "bias 2", "gate 2"]
    for index, label in enumerate(labels):
        y = 170 + 77 * index
        fill, ink = COLORS[["blue", "teal", "purple", "blue", "teal", "purple"][index]]
        fig.rect((355, y, 420, 64), fill, ink)
        fig.text((372, y + 12),
                 f"W{index + 1}, b{index + 1}  [{index}·dim : {index + 1}·dim]", 23)
        fig.arrow([(287, 415), (322, 415), (322, y + 32), (350, y + 32)])
        fig.arrow([(775, y + 32), (890, y + 32)])
        fig.rect((895, y, 550, 64), fill, ink)
        fig.text((912, y + 12), f"Linear {index + 1} → {label}  /  独立 scale", 23)
    fig.note("原来的六段输出按行一一对应；1+s 中的常量可加进对应 scale 投影的 bias。")
    fig.save()
    fig = Figure("patchify_rewrite", "Patchify：空间元素与投影输入一一对应",
                 "示例：单通道 4×4 输入，patch=2；颜色表示四个互不重叠的 patch。", 650)
    fig.text((65, 145), "空间输入", 25, ("#0f172a", True))
    palette = ["blue", "teal", "purple", "amber"]
    for row in range(4):
        for column in range(4):
            fill, ink = COLORS[palette[(row // 2) * 2 + column // 2]]
            x, y = 65 + column * 65, 205 + row * 65
            fig.rect((x, y, 60, 60), fill, ink)
            fig.text((x + 18, y + 13), str(row * 4 + column + 1), 24, ("#0f172a", False))
    fig.arrow([(330, 330), (410, 330)])
    fig.text((440, 180), "取左上 patch 并展平", 24, ("#0f172a", True))
    for index, value in enumerate([1, 2, 5, 6]):
        fig.rect((440 + index * 65, 290, 60, 60), "#e0f2fe", "#0369a1")
        fig.text((460 + index * 65, 305), str(value), 24, ("#0f172a", False))
    fig.text((440, 380), "同一元素顺序进入 Linear", 21, ("#0f172a", False))
    fig.arrow([(700, 320), (775, 320)])
    fig.card((780, 250, 275, 145), "权重投影", "每个 patch 使用\n同一组 Linear 权重")
    fig.arrow([(1055, 320), (1125, 320)])
    fig.text((1140, 145), "四个 patch token", 24, ("#0f172a", True))
    for index in range(4):
        fill, ink = COLORS[palette[index]]
        fig.rect((1140, 205 + index * 65, 300, 55), fill, ink)
        fig.text((1155, 216 + index * 65), f"token {index + 1}：投影特征", 22, ("#0f172a", False))
    fig.note("等价卷积：kernel=2×2，stride=2；把每个 Linear 输出行重排为相同元素顺序的卷积核。")
    fig.save()


def generate():
    """Generate all replacement and supplementary illustrations."""
    pipeline()
    hardware()
    swoosh()
    softmax()
    validation()
    flow("w4_representation", "W4 的三个层次：数值、编码、执行", "先确认模型的码域，再检查部署表示和实际收益。",
         [("量化语义", "权重码域 −7…7"), ("图 / 容器", "INT8 容器或 INT4 IR"),
          ("后端编码", "打包、字典与排列"), ("解码与 MAC", "权重 → 点积 → 缩放")],
         "4-bit 数值范围、4-bit 索引和 MAC 吞吐分别描述不同层次。")
    branches("yolo_split", ("YOLO 拆输出：按数值语义分配量化尺度", "坐标和概率分别使用各自的整数格点。"),
             ("检测 / Pose head", "原始分支输出"), [("boxes", "坐标尺度"), ("confidence", "概率尺度"),
             ("keypoint XY", "坐标尺度"), ("keypoint scores", "概率尺度")],
             "拆分可以改善分数量化，也会改变 concat、张量生命周期与搬运。")
    flow("state_float", "浮点状态边界：每次调用都转换整份历史", "状态的体积随层数与上下文增长。",
         [("第 t 次 NPU", "产生整数状态"), ("整份 DQ", "整数 → FP32"),
          ("浮点存储", "状态复制 / 保存"), ("整份 Q", "FP32 → 整数"), ("下一次 NPU", "消费历史状态")],
         "新增一个 token / chunk，外围却可能转换整份历史状态。")
    flow("state_integer", "整数状态直通：在表示一致的边界复用缓存", "dtype、布局、scale、zero-point 与码域共同决定能否直通。",
         [("第 t 次 NPU", "更新 INT8 / INT16"), ("整数持久状态", "直接保存量化码"),
          ("边界数值规则", "必要 clamp / rescale"), ("第 t+1 次 NPU", "消费整数状态")],
         "同尺度直通减少 Q/DQ；码域不一致时仍需保留对应的 clamp。")
    flow("quantized_mac", "整数卷积 / Linear：宽累加后，再回到输出码域", "常量权重采用对称量化；每个输出通道可以使用自己的权重尺度。",
         [("输入码", "qx − zx\n配合权重 qw"), ("宽累加", "A = Σ(qx−zx)qw\n再加整数 bias"),
          ("整数重缩放", "乘数 M / 移位 r\n表示 sx·sw / sy"), ("输出码", "加 zy、舍入、饱和\n映射回 A8 / A16")],
         "INT8 / INT16 主要描述边界张量；中间累加与缩放使用更宽的表示。")
    compare("precision_tradeoff", ("A8 → A16：分辨率提高，也改变整个工作集", "保持相同对称覆盖范围 R，比较理想均匀量化。"),
            ("A8", "刻度约 R / 127\n激活每元素 1 byte\n较小的状态与搬运量\n常规卷积默认 Acc32"),
            ("A16", "刻度约 R / 32767\n激活每元素 2 bytes\n分块、缓冲与 LUT 路径改变\n常规 scaled 路径可用 Acc48"),
            "同范围的理想刻度细约 258 倍；网络延迟仍由计算、非线性与访存共同决定。")
    compare("channel_scales", ("量化粒度：按输出通道给权重分配刻度", "Linear 权重按 [out, in] 排列时，每行对应一个输出特征。"),
            ("整张权重共用尺度", "行 1：范围大 ━━━━━━━━━\n行 2：范围小 ━━\n行 3：范围中 ━━━━━\n小范围行只能用少量格点"),
            ("每行 / 输出通道独立尺度", "行 1：s₁ → 独立利用码域\n行 2：s₂ → 独立利用码域\n行 3：s₃ → 独立利用码域\n输出重缩放承接各通道尺度"),
            "权重 per-channel 处理权重的范围差异；激活通道失衡还需单独处理。")
    compare("bn_folding", ("Conv + BatchNorm：固定统计量可以折进参数", "推理时 μ、σ²、γ、β 固定，令 a = γ / √(σ²+ε)。"),
            ("原始计算", "u = W·x + b\nBN(u) = a·(u−μ) + β\n卷积与标准化分开表达"),
            ("折叠后的卷积", "W′ = a·W\nb′ = a·(b−μ) + β\ny = W′·x + b′"),
            "输出数学关系保持；量化时观察 folding 后的权重和激活范围。")
    compare("linear_as_conv", ("Linear / Conv1D：换一种后端熟悉的表达", "把时间或 patch 位置放在空间组织中，把特征放在通道维。"),
            ("逐帧 Linear", "[时间 T, 输入特征 C]\n每帧计算同一个 W·x+b\n输出 [T, O]"),
            ("1×1 Conv", "每个位置独立做通道投影\n同一权重沿位置复用\nConv1D 可映射为 1×K Conv"),
            "网络语义与执行算子名称可以不同；实际布局由降低与传播阶段整理。")
    flow("rmsnorm_decomposition", "RMSNorm：平方、归约、查表与缩放相连", "低值区的输入扰动会被 rsqrt 更明显地放大。",
         [("平方", "x → x²"), ("均值", "sum(x²) / d"), ("稳定项", "t = mean + ε"),
          ("倒平方根", "rsqrt(t) / TABLE"), ("输出", "γ · x · rsqrt(t)")],
         "Pico-face 的均值可由固定 1/d 的 Linear 承接；MiniMind 重点细化 rsqrt 的低值区采样。")
    compare("dit_modulation", ("DiT 调制：一个大 Linear 拆成六个独立输出", "沿输出行分割同一组权重和 bias，保留原始浮点映射。"),
            ("Linear(dim, 6·dim)", "一次输出六组调制量\n再切出 scale / bias / gate\n共享范围可能受大分量支配"),
            ("6 × Linear(dim, dim)", "同一输入进入六个投影\n每组观察自己的分布\n分别确定激活量化尺度"),
            "拆分改变的是观察器和量化边界；1+s 中的常量还可以预先折进 bias。")
    compare("channel_equalization", ("通道均衡：把激活的范围差异转移给下一层权重", "正对角矩阵 D 调整各输入通道的幅度。"),
            ("原坐标系", "大通道幅度大，小通道幅度小\n激活共用一个 scale\ny = W·x + b"),
            ("均衡坐标系", "x′ = D⁻¹·x\nW′ = W·D\ny = W′·x′ + b"),
            "W′·x′ = W·x；激活更均衡，但仍要检查补偿后权重的量化误差。")
    compare("logits_centering", ("Logits 居中：去掉类别之间无关的公共偏移", "Softmax / log-softmax 对每一行的公共平移保持不变。"),
            ("投影输出 z = W·x+b", "整体基线可大幅漂移\n分类依赖同一行内的差值\n量化范围包含无关公共偏移"),
            ("减去类别均值", "每行权重减 mean_rows(W)\n偏置减 mean(b)\nz′ = z − mean(z)"),
            "把居中预先折进投影参数，可缩小范围，同时省去运行时词表均值计算。")
    flow("patchify_rewrite", "Patchify：展平再投影，可以改写为步进卷积", "patch 内特征顺序与卷积核排列一致时，按相同次序重排权重。",
         [("输入 latent", "空间张量"), ("原始表达", "取 patch → 展平\n每个 patch 做 Linear"),
          ("权重重排", "Linear 权重\nreshape 为卷积核"), ("等价表达", "Conv kernel = patch\nstride = patch")],
         "Unpatchify 可用固定 0/1 转置卷积执行空间重排；具体偏置与布局要随模型一起对应。")
    compare("lut_schedule", ("LUT 调度：表内容正确，还需要正确的生命周期",
                             "对应双语 Zipformer 的 INT16 Swoosh 问题；两张表使用同一 LUTRAM 地址。"),
            ("异常顺序", "DMA(exp 表)\nDMA(log 表)：覆盖同一位置\n随后执行 exp → 读到了错误表"),
            ("修正顺序", "DMA(exp 表) → 执行并完成\n再 DMA(log 表)\n执行 log，避免覆盖未使用的表"),
            "该工程使用 --disable-chaining 并审计 COP1；这是调度问题，与表的插值精度分别定位。")
    branches("memory_accounting", ("内存组成：静态、预留与实测高水位分开记", "每个池的高水位回答该池曾用多少；多个峰值的出现时刻可能不同。"),
             ("部署内存报告", "按区域与生命周期统计"),
             [("链接 / 静态 SRAM", "代码与静态对象：依据 map / ELF"),
              ("Method / arena 池", "池容量 + 实测高水位；KV 已在池内时只计一次"),
              ("Temporary / NPU scratch 池", "池容量 + 实测高水位；fast cache 另按实际区域归属"),
              ("Heap / Stack", "有插桩时记录峰值；未测项单独列出")],
             "独立池峰值之和不能直接称为同时发生的实测 SRAM 总峰值。")
    tensor_examples()


def update_document():
    """Replace Mermaid blocks and insert supplementary image references once."""
    path = ROOT / "docs/sections/model_deployment_quantization_principles_zh.md"
    text = path.read_text(encoding="utf-8")
    replacements = [
        ("deployment_routes", "TFLM 与 ExecuTorch 两条部署链"),
        ("u85_components", "U85 功能单元与数据流"),
        ("w4_representation", "W4 数值语义、编码与执行"),
        ("yolo_split", "YOLO 按语义拆分输出尺度"),
        ("swoosh_decomposition", "Swoosh 三分支分解"),
        ("softmax_decomposition", "Softmax 算子拆解"),
        ("state_float", "浮点状态边界的整份转换"),
        ("state_integer", "整数持久状态直通"),
        ("validation_layers", "同一输入下的逐层误差定位"),
    ]

    def embed(name: str, title: str) -> str:
        """Return a portable Markdown reference to a static PNG."""
        return f"![{title}](assets/model_quantization/{name}.png)"

    matches = list(re.finditer(r"```mermaid\n.*?```", text, re.S))
    if matches:
        if len(matches) != len(replacements):
            raise ValueError("Unexpected Mermaid figure count")
        for match, (name, title) in reversed(list(zip(matches, replacements))):
            text = text[:match.start()] + embed(name, title) + text[match.end():]
    insertions = [
        ("### 2.2 量化卷积/Linear 实际在计算什么", "quantized_mac", "量化卷积的宽累加与重缩放"),
        ("### 2.4 per-channel、per-row 与 per-tensor", "channel_scales", "权重量化粒度对比"),
        ("### 3.3 W8A16：主要提高激活分辨率", "precision_tradeoff", "A8 与 A16 的分辨率和工作集"),
        ("### 4.3 Pico-face：拆 Linear，给调制向量独立尺度", "dit_modulation", "DiT 调制投影拆分"),
        ("### 4.4 Zipformer：通道均衡把动态范围转移给权重", "channel_equalization", "通道均衡的数学关系"),
        ("### 4.5 Zipformer：利用 log-softmax 的平移不变性", "logits_centering", "Logits 居中与平移不变性"),
        ("### 5.2 Conv-BN folding：把标准化吸收到权重里", "bn_folding", "Conv-BN 参数折叠"),
        ("### 5.3 Linear 和时序卷积怎样变成二维卷积", "linear_as_conv", "Linear 与时序卷积的后端表达"),
        ("### 5.6 RMSNorm：先理解敏感性，再理解查表修正", "rmsnorm_decomposition", "RMSNorm 算子分解"),
        ("### 5.7 Patchify、Unpatchify：把数据重排交给熟悉的计算形式", "patchify_rewrite", "Patchify 与卷积改写"),
        ("### 8.2 双语 Zipformer：单表各自正确，组合后失败", "lut_schedule", "LUT 加载与使用的生命周期"),
        ("### 8.4 SRAM 只超几 KiB：预算还会影响调度方案", "memory_accounting", "部署内存的统计组成与峰值口径"),
    ]
    for heading, name, title in insertions:
        if f"/{name}.png" not in text:
            text = text.replace(heading + "\n", heading + "\n\n" + embed(name, title) + "\n", 1)
    text = text.replace(
        "Mermaid 需要支持 Mermaid 的 Markdown 阅读器；公式需要支持 LaTeX 数学渲染。\n"
        "两张 SVG 示意图可独立打开，图中的范围分配例子用于说明原理。",
        "流程、组成与算子分解均使用静态图片，新增图提供 PNG 与 SVG 两种格式。\n"
        "PNG 直接嵌入正文，SVG 可独立打开和放大；公式需要支持 LaTeX 数学渲染。\n"
        "图中的范围分配例子用于说明原理。")
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    generate()
    update_document()
    print(f"Generated {len(list(OUTPUT.glob('*.png')))} static PNG figures with SVG sources.")
