import torch
import json
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image
import numpy as np

# 导入我们写的模型
from model import RFDETRSegmentation


def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用设备: {device}")

    # 1. 加载标注文件，随便挑一张图来测试 (比如第0张)
    with open("data/annotations.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    test_sample = data[0]  # 测试第一张图
    img_path = test_sample["image_path"]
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
    image_tensor = transform(image).unsqueeze(0).to(device)  # 增加 batch 维度

    # 3. 初始化模型并加载权重
    print("[3] 正在加载训练好的模型权重...")
    model = RFDETRSegmentation(num_queries=50).to(device)
    # 加载权重 (严格匹配)
    model.load_state_dict(torch.load("reasoning_rfdetr_best.pth", map_location=device))
    model.eval()  # 切换到推理模式

    # 4. 执行前向推理
    print("[4] 模型思考与分割中...")
    with torch.no_grad():
        outputs = model(image_tensor, [text_prompt])

    # 5. 解析预测结果
    # outputs["pred_logits"] 形状: [1, 50, 2]
    # outputs["pred_masks"] 形状:  [1, 50, 512, 512]

    # 算出 50 个 Query 中，预测为前景（类别1）的概率
    probs = outputs["pred_logits"][0].softmax(dim=-1)
    foreground_scores = probs[:, 1]

    # 找到得分最高的那个 Query
    best_query_idx = foreground_scores.argmax().item()
    best_score = foreground_scores[best_query_idx].item()
    print(f"[5] 命中目标！最高置信度: {best_score:.4f} (来自 Query #{best_query_idx})")

    # 提取对应的 Mask，使用 Sigmoid 将其转换到 0~1，并二值化 (阈值0.5)
    best_mask = outputs["pred_masks"][0, best_query_idx].sigmoid()
    binary_mask = (best_mask > 0.5).cpu().numpy()

    # 6. 结果可视化
    # 还原原图用于展示
    img_show = image_tensor[0].cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_show = std * img_show + mean
    img_show = np.clip(img_show, 0, 1)

    plt.figure(figsize=(10, 5))

    # 左边：原图
    plt.subplot(1, 2, 1)
    plt.title("Original Image", fontsize=12)
    plt.imshow(img_show)
    plt.axis("off")

    # 右边：预测的Mask叠加在原图上
    plt.subplot(1, 2, 2)
    plt.title(f"Predicted Mask (Score: {best_score:.2f})", fontsize=12)
    plt.imshow(img_show)
    # 用半透明的红色(Reds)覆盖在原图上
    plt.imshow(binary_mask, cmap='Reds', alpha=0.6)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("inference_result.png")
    print("\n推理完成 可视化结果已保存为 inference_result.png")


if __name__ == "__main__":
    run_inference()
