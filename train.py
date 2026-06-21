import torch
from torch.utils.data import DataLoader
import torch.optim as optim

from dataset import ReasoningSegDataset
from model import RFDETRSegmentation
from loss import HungarianMatcher, SetCriterion


def train():
    # 1. 基础设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"开始训练！使用设备: {device}")

    epochs = 20
    batch_size = 2  # 显存如果不够可以改为1

    # 2. 加载数据
    dataset = ReasoningSegDataset(json_path="data/annotations.json", img_size=512)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"📦 数据加载完成，共有 {len(dataset)} 个样本。")

    # 3. 初始化模型
    model = RFDETRSegmentation(num_queries=50).to(device)
    model.freeze_backbones()  # 冻结骨干，加速训练
    model.train()

    # 4. 初始化匹配器与损失函数
    matcher = HungarianMatcher()
    criterion = SetCriterion(matcher).to(device)  # <--- 在这里加上 .to(device)


    # 5. 初始化优化器 (AdamW对Transformer最好)
    # 过滤掉被冻结的参数，只优化需要梯度的参数
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    # 6. 开始 Epoch 循环
    for epoch in range(epochs):
        epoch_loss = 0.0

        for step, (images, masks, texts) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)  # shape: [B, 1, 512, 512]

            # --- A. 组装 Targets 格式 ---
            # SetCriterion 要求的格式是 List[Dict]
            targets = []
            for i in range(images.shape[0]):
                targets.append({
                    "labels": torch.tensor([1], dtype=torch.int64, device=device),  # 前景类别固定为1
                    "masks": masks[i]  # [1, 512, 512]
                })

            # --- B. 前向传播 ---
            outputs = model(images, texts)

            # --- C. 计算损失 ---
            loss_dict = criterion(outputs, targets)

            # 损失加权 (这是DETR官方推荐的权重比例)
            weight_dict = {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 2.0}

            loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys())

            # --- D. 反向传播与优化 ---
            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪 (防止Transformer训练初期梯度爆炸)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)

            optimizer.step()

            epoch_loss += loss.item()

            # 打印每个 Step 的 Loss 细节
            if step % 5 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}] Step [{step}/{len(dataloader)}] "
                      f"Total Loss: {loss.item():.4f} | "
                      f"CE: {loss_dict['loss_ce'].item():.4f}, "
                      f"Mask: {loss_dict['loss_mask'].item():.4f}, "
                      f"Dice: {loss_dict['loss_dice'].item():.4f}")

        # 计算 Epoch 的平均 Loss
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{epochs}] 结束，平均 Loss: {avg_loss:.4f}\n")

    # 7. 训练结束，保存模型权重
    torch.save(model.state_dict(), "reasoning_rfdetr_best.pth")
    print("训练完成 模型权重已保存为 reasoning_rfdetr_best.pth")


if __name__ == "__main__":
    train()
