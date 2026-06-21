# Reasoning RF-DETR：基于多模态推理的开放世界图像分割系统

一个结合 MLLM（多模态大语言模型）、Grounding DINO 和 SAM 自动构建数据集，并训练 RF-DETR 端到端分割模型的完整闭环项目。

---

## 目录

- [一、项目简介](#一项目简介)
- [二、核心创新点](#二核心创新点)
- [三、系统架构总览](#三系统架构总览)
- [四、项目目录结构](#四项目目录结构)
- [五、各脚本详细说明](#五各脚本详细说明)
- [六、执行顺序](#六执行顺序)
- [七、环境配置](#七环境配置)
- [八、快速开始](#八快速开始)
- [九、核心算法解析](#九核心算法解析)
- [十、效果展示](#十效果展示)
- [十一、已知问题与改进方向](#十一已知问题与改进方向)
- [十二、技术栈](#十二技术栈)

---

## 一、项目简介

### 1.1 这是什么项目

本项目实现了一条**"零代码全自动打标 → 端到端带空间感知的分割模型训练 → 工业级推理"**的完整闭环流水线。

用户只需输入一句自然语言指令（如"分割出所有可以移动的软装家具"），系统就能完成以下工作：调用大模型理解指令语义，自动在图像中定位目标，生成像素级分割掩码，并训练一个轻量级端到端模型来完成同样的任务。

**注意：当前模型为简易测试版本，用于快速验证流水线可行性。** 模型采用基础的 ResNet50 + BERT + Transformer 架构，文本注入方式为简单的 mean-pooling 加法，Mask Head 使用单尺度特征图点积。该版本在少量数据上可跑通全流程，但分割精度和泛化能力有限。如需用于实际场景，建议参考第十一节中的改进方向进行优化。

### 1.2 解决什么问题

传统图像分割模型需要大量人工标注的像素级Mask，标注成本极高。本项目通过 MLLM + Grounding DINO + SAM 三级流水线实现零人工标注，大幅降低数据构建成本。

### 1.3 应用场景

- 候诊室和办公室软装识别与一键消除
- 工地危险物检测与分割
- 桥梁和机械结构缺陷定位
- 室内设计辅助（光照区域分析、家具布局规划）

---

## 二、核心创新点

**创新点一：三级自动打标流水线。** MLLM负责语义理解，Grounding DINO负责开放世界定位，SAM负责像素级分割，三者串联实现零人工标注。

**创新点二：推理式文本引导分割。** 不是简单的"分割猫"，而是接受复杂推理指令，例如"找出下午会被阳光直射的地板区域"。

**创新点三：轻量级RF-DETR架构。** 使用ResNet50作为视觉骨干、BERT作为文本编码器、Transformer进行跨模态融合，冻结骨干网络后单卡即可训练。

**创新点四：2D空间位置编码。** 注入行列位置信息，让Transformer具备空间方向感。

**创新点五：匈牙利二分图匹配。** 解决50个Query无序输出与真实标签之间的梯度分配问题。

---

## 三、系统架构总览

整个系统分为两个解耦的阶段。

**阶段一：数据自动构建（离线预处理）**

原始图片和中文推理指令首先送入MLLM API（GPT-4o），大模型理解指令语义后输出英文实体词，例如输入"分割出所有可以移动的软装家具"，输出"chairs, coffee table, plant"。这些英文实体词送入Grounding DINO，它在图像上预测出多个Bounding Box，将沙发、茶几、绿植等目标用矩形框锁定。这些Box坐标送入SAM，SAM沿着物体的实际边缘切出像素级的高清Mask。最后，脚本自动将原图、中文原指令、合并后的高清Mask、所有Bbox坐标打包写入JSON文件，形成可训练的数据集。

**阶段二：端到端模型训练与推理**

AdvancedRFDETR模型接收图像和文本指令作为输入。ResNet50提取视觉特征并注入2D空间位置编码，BERT提取文本语义特征并与Transformer的Object Queries融合，Transformer编解码器计算跨模态注意力，Mask Head将解码输出与图像特征图进行点积生成最终Mask。训练时使用匈牙利匹配器找到与真实标签最匹配的Query，对该Query计算分类损失和分割损失，对其余Query计算背景惩罚损失。推理时取置信度最高的Query对应的Mask作为最终输出。

---

## 四、项目目录结构

```text
Reasoning_RFDETR/
│
├── weights/                              # 存放基础模型权重
│   └── sam_vit_h_4b8939.pth              # (必须手动下载) SAM的视觉大模型权重
│
├── models/                               # 存放自动下载的预训练模型
│   ├── grounding-dino-base/              # Grounding DINO权重
│   └── bert-base-chinese/                # BERT中文权重
│
├── raw_waiting_room_photos/              # 【输入】原始待标注图片
│   └── *.jpg                             # 60张候诊室照片
│
├── waiting_room_reasoning_dataset/       # 【输出】自动生成的真实数据集
│   ├── images/                           # 去重后的原图
│   ├── masks/                            # 合并后的像素级Mask
│   └── annotations.json                  # 标注文件
│
├── data/                                 # 玩具数据集（调试用）
│   ├── images/
│   ├── masks/
│   └── annotations.json
│
├── auto_labeling_pipeline.py             # 【核心】自动打标流水线
├── train_real_data.py                    # 【核心】真实数据训练脚本
├── inference_real_data.py                # 【核心】真实数据推理脚本
├── loss.py                               # 损失函数与匈牙利匹配器
├── model.py                              # 早期版本模型定义
├── dataset.py                            # 玩具数据集Dataset类
├── train.py                              # 玩具数据训练脚本
├── inference.py                          # 玩具数据推理脚本
├── generate_toy_data.py                  # 玩具数据生成脚本
├── test_dataloader.py                    # DataLoader调试脚本
│
├── reasoning_rfdetr_best.pth             # 玩具数据训练权重 (~528MB)
├── advanced_rfdetr_waiting_room.pth      # 真实数据训练权重 (~528MB)
├── inference_result.png                  # 玩具数据推理结果
├── inference_real_result.png             # 真实数据推理结果
├── dataloader_test_result.png            # DataLoader测试可视化
│
├── README.MD                             # 部署使用手册
├── PROJECT_GUIDE.md                      # 本文档（项目详尽说明）
└── 代码介绍.txt                           # 开发历史记录
```

---

## 五、各脚本详细说明

### 5.1 `generate_toy_data.py` —— 玩具数据生成器

**角色：** 调试辅助脚本。

**功能：** 用OpenCV自动生成几何图形作为假图，同时生成对应的白底黑块Mask，并配上中文推理文字。随机生成红、绿、蓝三种颜色的矩形，在图片上画实心矩形，在Mask上同一位置设为白色（代表目标），背景为黑色。为每张图生成对应的中文描述文本，如"画面中那个红色的方形物体"。所有数据保存到 `data/` 目录下。

**输入：** 无，自动随机生成。

**输出：** `data/images/` 目录下的JPG图片、`data/masks/` 目录下的PNG掩码、`data/annotations.json` 标注文件。

**运行命令：** `python generate_toy_data.py`

---

### 5.2 `dataset.py` —— 玩具数据集Dataset类

**角色：** 数据管道，被 `train.py`、`inference.py` 和 `test_dataloader.py` 导入使用。

**功能：** 定义 `ReasoningSegDataset` 类，继承自 `torch.utils.data.Dataset`。读取 JSON 标注文件，对图像进行 Resize到512、ToTensor转换、ImageNet标准归一化（均值[0.485,0.456,0.406]，标准差[0.229,0.224,0.225]）。对Mask进行 Resize到512（使用NEAREST插值保持二值性）、ToTensor转换、二值化（大于0.5的设为1，其余为0）。每次调用返回图像Tensor、Mask Tensor和文本字符串。

**核心类：** `ReasoningSegDataset`

---

### 5.3 `test_dataloader.py` —— DataLoader调试脚本

**角色：** 调试验证脚本。

**功能：** 实例化Dataset和DataLoader，抓取一个batch的数据，打印图像和Mask的维度信息（期望图像为[2,3,512,512]，Mask为[2,1,512,512]），打印文本内容。将第一张图逆归一化后与Mask并排可视化，保存为图片。目的是在进入训练之前确认数据管道完全正确，防止黑盒报错。

**输出：** `dataloader_test_result.png`

**运行命令：** `python test_dataloader.py`

---

### 5.4 `loss.py` —— 损失函数与匹配器

**角色：** 核心算法模块，解决RF-DETR架构中50个无序Query输出与真实标签之间的梯度计算问题。

**包含三个核心组件：**

**组件一：HungarianMatcher（匈牙利匹配器）。** 模型输出50个预测结果，但真实标签通常只有1个目标。匹配器首先计算每个预测与真实目标之间的代价矩阵，代价由三部分组成：类别代价（预测类别与真实类别的负对数概率）、BCE代价（预测Mask与真实Mask的二值交叉熵）、Dice代价（预测Mask与真实Mask的Dice系数）。然后使用scipy的`linear_sum_assignment`算法找出代价最小的那个Query作为正样本匹配，其余49个Query标记为背景。匹配过程在`torch.no_grad`下进行，不参与梯度计算。

**组件二：SetCriterion（集合损失准则）。** 基于匹配器的结果计算最终损失。对匹配成功的Query计算分类交叉熵损失（CE Loss）、掩码二值交叉熵损失（BCE Loss）和Dice损失。对未匹配的49个Query计算背景惩罚损失，背景类权重设为0.1以降低惩罚力度，防止网络将所有Query都预测为背景。损失权重比例为 `loss_ce` 权重1.0、`loss_mask` 权重5.0、`loss_dice` 权重2.0。

**组件三：辅助损失函数。** `dice_loss` 专门用于优化分割掩码的边缘质量，计算预测Mask和真实Mask的Dice系数（2倍交集除以并集），损失值为1减去Dice系数。`sigmoid_focal_loss` 用于处理类别极度不平衡问题，通过降低易分类样本的权重让模型聚焦于难分类样本，该函数已实现但尚未在训练中启用。

---

### 5.5 `model.py` —— 早期版本模型定义

**角色：** 早期模型版本，用于玩具数据验证。

**核心类：** `RFDETRSegmentation`

**架构说明：** 视觉部分使用ResNet50作为骨干网络，去掉最后两层（全局池化和全连接层），输出2048通道的特征图，通过1x1卷积投影到256维。文本部分使用`bert-base-chinese`的Tokenizer和Encoder，将文本编码为768维向量，通过线性层投影到256维，然后对所有token的向量做mean-pooling得到全局文本向量。Transformer使用PyTorch内置的`nn.Transformer`，编码器和解码器各4层，8个注意力头，batch_first模式。Query Embedding是一个可学习的嵌入层，50个Query各256维，加上全局文本向量后作为Transformer解码器的输入。三个预测头：`class_head`输出2类（背景和前景），`bbox_head`输出4个坐标值（经过sigmoid归一化到0-1），`mask_proj`将解码输出投影后与图像特征图做点积生成Mask，最后上采样回原图尺寸。

**文本注入方式：** BERT全局向量通过mean-pooling后直接加到所有50个Query上，所有Query获得相同的文本信息。

**与`train_real_data.py`中AdvancedRFDETR的区别：** 无2D空间位置编码，文本注入方式更简单。

---

### 5.6 `train.py` —— 玩具数据训练脚本

**角色：** 玩具数据训练闭环。

**功能：** 加载 `data/annotations.json` 玩具数据集，实例化 `RFDETRSegmentation` 模型，冻结ResNet50和BERT骨干网络以节省显存和加速训练。使用HungarianMatcher和SetCriterion计算损失，AdamW优化器（学习率1e-4），训练20个epoch，batch_size为2，图像尺寸512。每个step打印分类损失、Mask损失和Dice损失的详细数值。训练结束后保存模型权重。

**超参数：** epochs=20，batch_size=2，lr=1e-4，img_size=512。

**损失权重：** loss_ce权重1.0，loss_mask权重5.0，loss_dice权重2.0。

**输出：** `reasoning_rfdetr_best.pth`

**运行命令：** `python train.py`

---

### 5.7 `inference.py` —— 玩具数据推理脚本

**角色：** 玩具数据推理验证。

**功能：** 加载训练好的 `reasoning_rfdetr_best.pth` 权重，取玩具数据集的第0张图进行前向推理。对50个Query的预测logits做softmax得到前景概率，取置信度最高的Query对应的Mask，用sigmoid转换后以0.5为阈值二值化。将原图逆归一化后与预测Mask叠加可视化，左侧显示原图，右侧显示红色半透明Mask叠加结果。

**输出：** `inference_result.png`

**运行命令：** `python inference.py`

---

### 5.8 `auto_labeling_pipeline.py` —— 自动打标流水线

**角色：** 最核心的数据生产引擎，实现零人工标注。

**功能：** 遍历 `raw_waiting_room_photos/` 目录中的所有原始图片，对每张图片和每条推理指令执行三级流水线，最终生成可训练的数据集。

**三级流水线详解：**

**第一级：MLLM推理（`step1_mllm_reasoning`方法）。** 将图片编码为base64格式，连同中文推理指令一起发送给GPT-4o API。系统提示词要求大模型只输出极短的英文名词短语，不能输出完整句子。大模型返回英文实体词后，代码进行防杠精过滤：如果输出包含"None"、"unable"、"cannot"等词，或者输出超过15个词，则判定为无法识别，跳过该条数据。这是保证数据集质量的核心防线。

**第二级：Grounding DINO定位（`step2_grounding_dino`方法）。** 将图像和英文实体词送入Grounding DINO模型进行开放世界目标检测。使用box_threshold=0.35和text_threshold=0.25过滤低置信度检测结果。代码包含try-except兼容机制，处理不同版本transformers库的API差异。输出为Bounding Box列表和对应的置信度分数。

**第三级：SAM分割（`step3_sam_segmentation`方法）。** 将原图转换为NumPy数组送入SAM的predictor，将DINO输出的Box坐标通过SAM的transform模块转换到模型坐标系，调用`predict_torch`进行分割。多个物体的Mask合并为一个整体Mask，保存为PNG文件。

**最终输出：** 在 `waiting_room_reasoning_dataset/` 目录下生成 `images/` 子目录（去重后的原图）、`masks/` 子目录（合并后的Mask）和 `annotations.json` 标注文件。每条标注包含 `image_path`、`mask_path`、`text`（中文原指令）、`mllm_visual_prompt`（MLLM输出的英文实体词）、`bboxes`（DINO检测到的所有Bounding Box坐标）。

**运行命令：** `python auto_labeling_pipeline.py`

**注意事项：** 运行前需在脚本底部配置API_KEY和BASE_URL，需将原始图片放入 `raw_waiting_room_photos/` 目录，需在 `reasoning_tasks` 列表中定义推理指令。

---

### 5.9 `train_real_data.py` —— 真实数据训练脚本

**角色：** 核心训练脚本，定义终极版模型并执行训练闭环。

**核心类：** `AdvancedRFDETR`。相比`model.py`中的`RFDETRSegmentation`，增加了2D空间位置编码。

**AdvancedRFDETR架构详解：**

**视觉分支：** ResNet50提取特征图，输出尺寸为[B,2048,H/32,W/32]，通过1x1卷积投影到256维。然后注入2D空间位置编码：`row_embed`和`col_embed`是两个可学习参数，分别编码行位置和列位置信息，拼接后加到图像特征上，让Transformer具备空间方向感。最后将特征图展平为序列[B,256,H*W/1024]作为Transformer编码器的输入。

**文本分支：** 使用`bert-base-chinese`的Tokenizer和Encoder，将文本编码后通过线性层投影到256维，对所有token做mean-pooling得到全局文本向量[B,1,256]。

**跨模态融合：** 50个可学习的Query Embedding加上全局文本向量后作为Transformer解码器的输入。Transformer编码器处理图像序列，解码器通过交叉注意力机制让每个Query关注图像中与文本相关的区域。

**预测头：** `class_head`输出[B,50,2]的分类logits，`bbox_head`输出[B,50,4]的归一化坐标，`mask_proj`将解码输出投影后与图像特征图做einsum点积生成[B,50,H/32,W/32]的Mask，最后通过双线性插值上采样回[B,50,512,512]。

**训练配置：** 加载 `waiting_room_reasoning_dataset/annotations.json` 真实数据集，冻结ResNet50和BERT骨干网络，AdamW优化器（学习率1e-4），训练80个epoch，batch_size为2，图像尺寸512。损失权重为loss_ce权重1.0、loss_mask权重5.0、loss_dice权重2.0。使用梯度裁剪（max_norm=0.1）防止Transformer训练初期的梯度爆炸。

**输出：** `advanced_rfdetr_waiting_room.pth`

**运行命令：** `python train_real_data.py`

---

### 5.10 `inference_real_data.py` —— 真实数据推理脚本

**角色：** 最终验收推理脚本。

**功能：** 加载训练好的 `advanced_rfdetr_waiting_room.pth` 权重，取真实数据集的第13张图（可修改索引）进行前向推理。对50个Query的预测logits做softmax得到前景概率，取置信度最高的Query对应的Mask，用sigmoid转换后以0.5为阈值二值化。将原图逆归一化后与预测Mask叠加可视化，使用jet伪彩色映射让分割区域更加醒目。

**输出：** `inference_real_result.png`

**运行命令：** `python inference_real_data.py`

---

## 六、执行顺序

整个项目的执行分为两个阶段，建议先跑通玩具数据验证链，再跑真实数据生产链。

### 阶段零：环境准备（一次性操作）

安装Python依赖包，包括torch、torchvision、transformers、opencv-python、pillow、openai、tqdm、matplotlib、huggingface_hub、scipy。安装Segment Anything官方库。手动下载`sam_vit_h_4b8939.pth`权重文件放入`weights/`目录。首次运行脚本时会自动从国内镜像下载grounding-dino-base和bert-base-chinese到`models/`目录。

### 阶段A：玩具数据验证链（快速验证流水线是否跑通）

**第一步：** 运行 `python generate_toy_data.py`，生成20张几何图形假图和对应的Mask，保存在`data/`目录。

**第二步：** `dataset.py`被其他脚本导入使用，无需单独执行。

**第三步：** 运行 `python test_dataloader.py`，验证DataLoader输出的维度是否正确，可视化图片和Mask，确认数据管道无误。

**第四步：** 运行 `python train.py`，在玩具数据上训练20个epoch，生成`reasoning_rfdetr_best.pth`权重文件。

**第五步：** 运行 `python inference.py`，加载权重对玩具数据进行推理，生成`inference_result.png`可视化结果。至此玩具数据闭环完成，证明数据管道、模型、损失函数、推理全链路跑通。

### 阶段B：真实数据生产链

**第六步：** 运行 `python auto_labeling_pipeline.py`。运行前需在脚本底部配置API_KEY和BASE_URL，将原始图片放入`raw_waiting_room_photos/`目录，在`reasoning_tasks`列表中定义推理指令。脚本遍历所有原始图片，对每张图执行MLLM推理、DINO定位、SAM分割三级流水线，生成`waiting_room_reasoning_dataset/`数据集。这一步最耗时，60张图乘以3条指令最多180次API调用。

**第七步：** 运行 `python train_real_data.py`，在真实数据上训练80个epoch，生成`advanced_rfdetr_waiting_room.pth`权重文件。

**第八步：** 运行 `python inference_real_data.py`，加载权重对真实数据进行推理，生成`inference_real_result.png`可视化结果。至此真实数据闭环完成。

### 脚本间的导入依赖关系

- `train.py` 导入 `dataset.py`（ReasoningSegDataset类）、`model.py`（RFDETRSegmentation类）、`loss.py`（HungarianMatcher和SetCriterion类）
- `test_dataloader.py` 导入 `dataset.py`
- `inference.py` 导入 `model.py`
- `train_real_data.py` 导入 `loss.py`，并在文件内部定义了RealReasoningDataset类和AdvancedRFDETR类
- `inference_real_data.py` 从 `train_real_data.py` 导入 AdvancedRFDETR类
- `auto_labeling_pipeline.py` 和 `generate_toy_data.py` 独立运行，无项目内部依赖

---

## 七、环境配置

### 7.1 硬件要求

| 项目 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | NVIDIA GPU, 8GB显存 | 12GB+显存 |
| CUDA | 11.8+ | 12.0+ |
| 内存 | 16GB | 32GB |
| 硬盘 | 10GB（含模型权重） | 20GB |

### 7.2 软件依赖安装

**第一步，安装PyTorch（CUDA 11.8版本）：**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**第二步，安装基础依赖（使用清华镜像加速）：**
```bash
pip install transformers opencv-python pillow openai tqdm matplotlib huggingface_hub scipy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**第三步，安装Segment Anything官方库：**
```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 7.3 模型权重下载

| 权重 | 大小 | 下载方式 |
|------|------|----------|
| `sam_vit_h_4b8939.pth` | ~2.4GB | [手动下载](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) → `weights/` |
| `grounding-dino-base` | ~700MB | 首次运行自动下载（国内镜像） |
| `bert-base-chinese` | ~400MB | 首次运行自动下载（国内镜像） |

### 7.4 API配置

在 `auto_labeling_pipeline.py` 脚本底部修改 `API_KEY` 和 `BASE_URL` 变量。API_KEY填写你的大模型API密钥，BASE_URL填写兼容OpenAI格式的API地址。

---

## 八、快速开始

### 最简流程（跑通真实数据只需四步）

**第一步：** 将你的原始图片放入 `raw_waiting_room_photos/` 目录。

**第二步：** 编辑 `auto_labeling_pipeline.py` 底部的 `API_KEY` 和 `BASE_URL`，然后运行：
```bash
python auto_labeling_pipeline.py
```

**第三步：** 运行训练：
```bash
python train_real_data.py
```

**第四步：** 运行推理查看效果：
```bash
python inference_real_data.py
```

### 调试流程（用玩具数据快速验证）

依次运行：
```bash
python generate_toy_data.py
python test_dataloader.py
python train.py
python inference.py
```

---

## 九、核心算法解析

### 9.1 匈牙利匹配

DETR架构的核心挑战是模型输出50个Query预测，但每张图通常只有1个真实目标，需要确定哪个预测对应真实目标来计算损失。

解决方法是构建代价矩阵并使用匈牙利算法找最优匹配。代价矩阵由三部分组成：类别代价（预测类别概率的负对数）、BCE代价（预测Mask与真实Mask的二值交叉熵）、Dice代价（1减去Dice系数）。三个代价加权求和得到总代价矩阵，然后使用scipy的`linear_sum_assignment`算法找出代价最小的Query作为正样本匹配。匹配成功的Query计算分类损失和分割损失，其余49个Query标记为背景并计算背景惩罚损失（背景权重降低到0.1）。

### 9.2 Grounding DINO与SAM的分工

Grounding DINO和SAM虽然都涉及图像中的目标定位，但分工完全不同，是串联互补关系而非冗余。

| 维度 | Grounding DINO | SAM |
|------|---------------|-----|
| 输出 | 矩形Bounding Box | 像素级Mask |
| 精度 | 目标级（粗粒度） | 像素级（细粒度） |
| 输入 | 图像 + 文本 | 图像 + Box/Point提示 |
| 角色 | "在哪里"（语义定位） | "精确形状"（像素分割） |
| 能否单独使用 | 能，但只有粗糙矩形框 | 不能，需要提示告诉它切哪里 |

**为什么两个都要用：** 只用DINO只能得到粗糙的矩形框，无法做像素级分割。只用SAM则不知道要分割哪个物体，需要DINO提供Box提示。二者串联后，DINO负责开放世界理解和粗定位，SAM负责闭集精细分割，形成完整的"理解→定位→分割"流水线。

### 9.3 2D空间位置编码

Transformer本身不具备空间位置感知能力，需要显式注入位置信息。AdvancedRFDETR使用可学习的2D位置编码：`row_embed`编码行位置（50个位置各128维），`col_embed`编码列位置（50个位置各128维）。对于特征图上的每个位置，将其行编码和列编码拼接得到256维的位置向量，加到图像特征上。这样Transformer就能区分"左上角"和"右下角"的特征，具备空间方向感。

### 9.4 损失函数组合

训练使用三种损失的加权组合：

| 损失 | 权重 | 作用 |
|------|------|------|
| `loss_ce` (交叉熵) | 1.0 | 分类：前景 vs 背景 |
| `loss_mask` (BCE) | 5.0 | 像素级二分类 |
| `loss_dice` (Dice) | 2.0 | 优化Mask边缘重叠率 |

---

## 十、效果展示

| 文件 | 说明 |
|------|------|
| `dataloader_test_result.png` | DataLoader输出的图像和Mask并排可视化，用于验证数据管道正确性 |
| `inference_result.png` | 玩具数据推理结果，展示模型对几何图形的分割效果 |
| `inference_real_result.png` | 真实候诊室场景推理结果，展示模型在实际场景中的分割效果 |

---

## 十一、已知问题与改进方向

### 11.1 当前主要问题

**问题一（最高优先级）：训练数据量不足。** 当前数据集约180条标注数据，而DETR类模型通常需要数千到数万样本才能充分收敛。数据量少导致模型容易过拟合训练集，泛化能力差。

**问题二（最高优先级）：Focal Loss已实现但未启用。** `sigmoid_focal_loss`函数已在`loss.py`中完整实现，但SetCriterion中仍使用普通的交叉熵损失。50个Query中只有1个是前景，类别极度不平衡，Focal Loss能有效缓解此问题。

**问题三（高优先级）：文本注入方式过于简单。** 当前将BERT的全局向量通过mean-pooling后直接加到所有50个Query上，所有Query获得完全相同的文本信息，丧失了Query多样性。更好的做法是使用Cross-Attention让每个Query自主关注文本的不同部分。

**问题四（高优先级）：多目标场景强制单标签。** 当前代码假设每张图只有1个目标（labels固定为[1]），但实际数据中一张图可能包含多个物体（沙发、茶几、椅子、绿植等）。合并后的Mask包含多个不连通区域，匈牙利匹配只分配1个Query来拟合这个复杂组合，非常困难。

**问题五（中优先级）：位置编码使用随机初始化。** `row_embed`和`col_embed`使用`torch.rand`均匀随机初始化，对于位置编码来说远不如正弦编码或学习的正弦初始化稳定，加上数据量少，这些参数难以收敛到有意义的值。

**问题六（中优先级）：Mask分辨率低。** 图像特征图来自ResNet50最后一层，stride为32，512输入对应16x16的特征图。虽然通过双线性插值上采样回原尺寸，但细节已经丢失，小物体在特征图上可能只占1到2个像素。

**问题七（中优先级）：标签链路误差累积。** 训练标签经过GPT-4o到Grounding DINO到SAM三级传递，每一环都可能引入误差（MLLM幻觉、DINO漏检误检、SAM边界噪声），这些误差会固化进训练标签中。

### 11.2 改进方向

- **数据扩充：** 增加原始图片数量，目标将训练样本从180条提升到500条以上。添加数据增强模块，包括图像翻转、色彩扰动、随机裁剪，以及文本同义改写。
- **模型改进：** 将文本注入方式从简单的mean-pooling加法改为Cross-Attention机制。引入FPN多尺度特征融合，让Mask Head能利用高分辨率特征。将位置编码从随机初始化改为正弦编码初始化。
- **损失优化：** 在SetCriterion中启用已实现的`sigmoid_focal_loss`替换普通交叉熵损失。修改targets构建逻辑，支持一张图多个独立Mask的多目标匹配。
- **训练监控：** 划分训练集和验证集，每个epoch计算验证集上的mIoU指标。添加TensorBoard日志记录，跟踪损失曲线和指标变化，防止过拟合。

---

## 十二、技术栈

| 类别 | 技术 |
|------|------|
| 深度学习框架 | PyTorch, torchvision |
| 预训练模型 | ResNet50, BERT (bert-base-chinese) |
| 开放世界检测 | Grounding DINO (transformers) |
| 图像分割 | Segment Anything (SAM, vit_h) |
| 多模态大模型 | GPT-4o (OpenAI API) |
| 优化算法 | AdamW, 匈牙利算法 (scipy) |
| 数据处理 | OpenCV, PIL, NumPy |
| 可视化 | Matplotlib |

---

## License

本项目仅供学习和研究使用。

## 致谢

- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [DETR](https://github.com/facebookresearch/detr)
- [HuggingFace Transformers](https://github.com/huggingface/transformers)
