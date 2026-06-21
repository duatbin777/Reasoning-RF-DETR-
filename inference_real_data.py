import os
import torch
import json
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# 直接从训练脚本中导入带有空间位置编码的终极版模型
from train_real_data import AdvancedRFDETR


def run_real_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备: {device}")

    # 1. 加载我们自动生成的标注文件，挑一张图来测试 (比如第 0 张)
    dataset_dir = "waiting_room_reasoning_dataset"
    with open(os.path.join(dataset_dir, "annotations.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    # 修改这里的索引 (0 到 12)，看看不同图片的预测效果
    test_sample = data[13]
    img_path = test_sample["image_path"]
    # 既可以使用原来的中文指令，也可以试试 DINO 提取的英文特征
    text_prompt = test_sample["text"]

    print(f"\n[1] 测试图片: {img_path}")
    print(f"[2] 推理指令: {text_prompt}")

    # 2. 图像预处理
    image = Image.open(img_path).convert("RGB")
    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 3. 初始化模型并加载权重
    print("[3] 正在加载候诊室专属模型权重...")
    model = AdvancedRFDETR(num_queries=50).to(device)
    model.load_state_dict(torch.load("advanced_rfdetr_waiting_room.pth", map_location=device))
    model.eval()  # 切换到推理模式

    # 4. 执行前向推理
    print("[4] 模型思考与分割中...")
    with torch.no_grad():
        outputs = model(image_tensor, [text_prompt])

    # 5. 解析预测结果
    probs = outputs["pred_logits"][0].softmax(dim=-1)
    foreground_scores = probs[:, 1]

    best_query_idx = foreground_scores.argmax().item()
    best_score = foreground_scores[best_query_idx].item()
    print(f"[5] 命中目标！最高置信度: {best_score:.4f} (来自 Query #{best_query_idx})")

    # 提取对应的 Mask
    best_mask = outputs["pred_masks"][0, best_query_idx].sigmoid()
    binary_mask = (best_mask > 0.5).cpu().numpy()

    # 6. 结果可视化
    img_show = image_tensor[0].cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_show = std * img_show + mean
    img_show = np.clip(img_show, 0, 1)

    # 画图
    plt.figure(figsize=(12, 6))

    # 原图
    plt.subplot(1, 2, 1)
    plt.title("Original Waiting Room", fontsize=12)
    plt.imshow(img_show)
    plt.axis("off")

    # 预测的 Mask 叠加
    plt.subplot(1, 2, 2)
    plt.title(f"Predicted Mask (Score: {best_score:.2f})", fontsize=12)
    plt.imshow(img_show)
    plt.imshow(binary_mask, cmap='jet', alpha=0.5)  # 使用 jet 伪彩色，看起来更清晰
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("inference_real_result.png", bbox_inches='tight', dpi=150)
    print("\n推理完成 可视化结果已保存为 inference_real_result.png")


if __name__ == "__main__":
    run_real_inference()
