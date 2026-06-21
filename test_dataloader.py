#把数据抽出来打印一下维度，并且画出来看看。（防止黑盒报错）。
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import ReasoningSegDataset
import matplotlib.pyplot as plt


def test_pipeline():
    # 1. 实例化 Dataset
    dataset = ReasoningSegDataset(json_path="data/annotations.json", img_size=512)

    # 2. 实例化 DataLoader (batch_size=2 意味着每次吐出2张图)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    print(f"数据集总大小: {len(dataset)}")

    # 3. 抓取一个 Batch 的数据
    images, masks, texts = next(iter(dataloader))

    print("\n--- DataLoader 吐出的张量维度 ---")
    print(f"Images Shape: {images.shape}")  # 期望: [2, 3, 512, 512]
    print(f"Masks Shape:  {masks.shape}")  # 期望: [2, 1, 512, 512]
    print(f"Texts:        {texts}")  # 期望: 元组形式的两个字符串

    # 4. 逆归一化并可视化 (选第一张图)
    img_show = images[0].permute(1, 2, 0).numpy()
    # ImageNet 逆归一化公式
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_show = std * img_show + mean
    img_show = np.clip(img_show, 0, 1)

    mask_show = masks[0].squeeze().numpy()

    # 使用 matplotlib 画图
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Image (Un-normalized)")
    plt.imshow(img_show)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(mask_show, cmap='gray')
    plt.axis('off')

    plt.suptitle(f"Text Prompt: {texts[0]}", fontsize=14)
    plt.tight_layout()

    # 保存可视化结果而不是弹窗（防止服务器环境下报错）
    plt.savefig("dataloader_test_result.png")
    print("\n可视化结果已保存为 dataloader_test_result.png")


if __name__ == "__main__":
    test_pipeline()
