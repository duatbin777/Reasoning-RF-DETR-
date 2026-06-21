
# 智能推理分割系统 (Reasoning RF-DETR) 部署与使用手册

欢迎使用本系统。本项目结合了多模态大语言模型（MLLM）、Grounding DINO 和 SAM（Segment Anything），实现了一条**"零代码全自动打标 -> 端到端带有空间感知的分割模型训练 -> 工业级推理"**的完整闭环流水线。

**注意：当前模型为简易测试版本，用于快速验证流水线可行性。** 如需用于实际场景，请参考 PROJECT_GUIDE.md 中的改进方向进行优化。

---

## 一、项目目录结构要求

在开始之前，请确保您的项目文件夹结构如下：

```text
Reasoning_RFDETR/
│
├── weights/                          # 存放基础模型权重
│   └── sam_vit_h_4b8939.pth          # (必须手动下载) SAM的视觉大模型权重
│
├── models/                           # 存放自动下载的NLP/检测权重 (无需手动干预)
│   ├── grounding-dino-base/          # 自动下载的 DINO 模型
│   └── bert-base-chinese/            # 自动下载的 BERT 模型
│
├── raw_waiting_room_photos/          # 【用户输入】您需要打标的原始图片放在这里
├── waiting_room_reasoning_dataset/   # 自动生成的数据集目录 (由流水线自动创建)
│
├── auto_labeling_pipeline.py         # 核心脚本 1：全自动打标流水线
├── train_real_data.py                # 核心脚本 2：模型训练
├── inference_real_data.py            # 核心脚本 3：结果推理验证
├── loss.py                           # 损失函数与匹配器算法
└── ... (其他测试辅助脚本)
```

---

## 二、运行环境准备

本系统需要一张支持 CUDA 的 NVIDIA 显卡。请按照以下步骤配置环境：

**1. 安装基础依赖库（推荐使用国内清华源加速）：**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers opencv-python pillow openai tqdm matplotlib huggingface_hub scipy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**2. 安装官方 Segment Anything (SAM) 库：**
```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

**3. 手动下载 SAM 权重文件：**

点击下方链接下载 `sam_vit_h_4b8939.pth`（约2.4GB），并将其放置在项目根目录的 `weights/` 文件夹下。

[SAM 官方下载链接](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)

---

## 三、核心脚本功能与运行顺序

本系统分为三个核心阶段，请**严格按照以下顺序**运行脚本：

### 阶段一：全自动数据打标 (Auto-Labeling)

**脚本：** `auto_labeling_pipeline.py`

- **功能：** 遍历 `raw_waiting_room_photos` 里的原始图片，调用大模型 API 分析图片，再利用 DINO + SAM 自动生成高质量的分割掩码（Mask），最后打包成可训练的数据集。
- **准备工作：**
    1. 在脚本底部修改 `API_KEY` 和 `BASE_URL` 为您的大模型接口配置。
    2. 在脚本底部的 `reasoning_tasks` 列表中，写下您想要提取的目标指令（如"找出所有的沙发"）。
- **运行命令：**
    ```bash
    python auto_labeling_pipeline.py
    ```
- **预期结果：** 终端提示"数据集生成完毕"，并在 `waiting_room_reasoning_dataset/` 生成图片、Mask 和 `annotations.json`。

### 阶段二：训练端到端分割模型 (Training)

**脚本：** `train_real_data.py`

- **功能：** 读取阶段一生成的数据集，训练带有"二维空间位置编码"的 RF-DETR 模型。代码已自动冻结骨干网络，极大节省显存。
- **运行命令：**
    ```bash
    python train_real_data.py
    ```
- **预期结果：** 终端将打印 Epoch 和 Loss（如 Loss 从 5.0 降至 2.0 左右）。训练结束后，根目录会生成 `advanced_rfdetr_waiting_room.pth` 权重文件。

### 阶段三：推理与效果验证 (Inference)

**脚本：** `inference_real_data.py`

- **功能：** 加载训练好的 `.pth` 权重，针对某一张图片和特定指令进行前向推理，并输出可视化结果。
- **运行命令：**
    ```bash
    python inference_real_data.py
    ```
- **预期结果：** 根目录生成 `inference_real_result.png` 图片，左侧为原图，右侧为带有彩色高亮 Mask 的预测结果。

---

## 四、常见问题排查指南 (Troubleshooting)

在运行过程中，如果遇到以下问题，请参考相应的解决方案：

### 问题 1：网络超时下载失败 `[WinError 10060] ConnectTimeout`

- **现象：** 运行 `auto_labeling_pipeline.py` 或 `train_real_data.py` 时，卡在加载模型阶段，随后抛出 HTTPX 超时错误。
- **原因：** 系统在首次运行时需要从 HuggingFace 下载 DINO 或 BERT 的权重，受限于国内网络环境导致连接中断。
- **解决办法：** 代码中已经内置了国内镜像源 (`hf-mirror.com`) 的断点续传功能。如果失败，**只需重新运行脚本即可**，它会接着上次的进度继续下载。一旦下载完成缓存到 `./models` 目录，以后运行都将是秒开的单机离线状态。

### 问题 2：提示 `GroundingDinoProcessor... unexpected keyword argument 'box_threshold'`

- **现象：** 早期打标时可能出现此报错，但流水线未中断。
- **原因：** `transformers` 库的版本更迭导致 API 参数变化。
- **解决办法：** **无需处理。** 我们的代码中已经加入了 `try-except` 的鲁棒性兼容机制，即使底层库报错，代码也会自动切换到手动过滤模式，保证流水线平稳运行。

### 问题 3：打标时提示 `MLLM 无法识别或未按格式输出，跳过该指令`

- **现象：** 日志中频繁出现该警告，某些图片没有生成 Mask。
- **原因：** 这是系统的**"防杠精与防幻觉机制"**在发挥作用。当图片中确实不存在指令描述的物体（例如要求找承重墙，但图里只有沙发），或者大模型无法确定时，为了防止产生垃圾数据污染训练集，系统会主动抛弃该条数据。
- **解决办法：** 正常现象，无需干预。这也是保证生成高质量数据集的核心防线。

### 问题 4：画图时出现 `UserWarning: Glyph missing from font(s)`

- **现象：** 终端报警缺少字体，生成的图片标题里中文变成了"小方块"。
- **原因：** Python 的 `matplotlib` 绘图库默认不支持中文字体。
- **解决办法：** 完全不影响模型效果，忽略即可。如果需要解决，可在脚本开头加入几行配置系统字体的代码（如指定 SimSun）。

### 问题 5：显存溢出 `CUDA out of memory`

- **现象：** 训练阶段程序崩溃，提示 OOM。
- **解决办法：** 打开 `train_real_data.py`，找到 `batch_size=2`，将其修改为 `batch_size=1`。如果仍溢出，可以尝试缩小输入图片的尺寸（将 `img_size=512` 改为 `384`）。

---

*(手册结束)*
