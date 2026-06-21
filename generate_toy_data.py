# 自动生成测试数据的脚本
import os
import cv2
import json
import numpy as np


def create_toy_dataset(num_samples=10):
    # 创建目录
    os.makedirs("data/images", exist_ok=True)
    os.makedirs("data/masks", exist_ok=True)

    annotations = []

    print("开始生成 Toy Dataset...")
    for i in range(num_samples):
        # 1. 创建一张黑色背景的图片 (512x512)
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)  # Mask是单通道灰度图

        # 随机生成一个矩形的位置
        x1, y1 = np.random.randint(50, 200, 2)
        w, h = np.random.randint(100, 200, 2)
        x2, y2 = x1 + w, y1 + h

        # 随机决定颜色 (红、绿、蓝) 和对应的文字描述
        color_choice = np.random.choice(['红色', '绿色', '蓝色'])
        color_bgr = (0, 0, 255) if color_choice == '红色' else \
            (0, 255, 0) if color_choice == '绿色' else \
                (255, 0, 0)

        # 在图片上画实心矩形
        cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, -1)
        # 在Mask上，该区域设为255(白色，代表目标)，背景为0(黑色)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

        # 文件路径
        img_name = f"image_{i:03d}.jpg"
        mask_name = f"mask_{i:03d}.png"
        img_path = os.path.join("data/images", img_name)
        mask_path = os.path.join("data/masks", mask_name)

        # 保存图片和Mask
        cv2.imwrite(img_path, img)
        cv2.imwrite(mask_path, mask)

        # 模拟需要推理的文本（实际任务中，这里是MLLM输出的描述）
        reasoning_text = f"画面中那个{color_choice}的方形物体"

        annotations.append({
            "image_path": img_path,
            "mask_path": mask_path,
            "text": reasoning_text
        })

    # 保存 JSON 标注文件
    with open("data/annotations.json", "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=4)

    print(f"成功生成 {num_samples} 条数据！保存在 data/ 目录下。")


if __name__ == "__main__":
    create_toy_dataset(20)  # 生成20张图用来测试
