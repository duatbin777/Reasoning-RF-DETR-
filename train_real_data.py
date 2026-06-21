import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import torch.optim as optim
import warnings
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import snapshot_download

warnings.filterwarnings("ignore")
# 强制使用国内镜像站
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 注释掉离线模式，允许首次完整下载
# os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 引入之前的 Loss 函数
from loss import HungarianMatcher, SetCriterion


# 1. 适配新数据集的 Dataset
class RealReasoningDataset(Dataset):
    def __init__(self, json_path, img_size=512):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.annotations = json.load(f)
        self.img_size = img_size
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        anno = self.annotations[idx]
        image = Image.open(anno['image_path']).convert('RGB')
        mask = Image.open(anno['mask_path']).convert('L')
        text = anno['text']

        image_tensor = self.img_transform(image)
        mask_tensor = self.mask_transform(mask)
        mask_tensor = (mask_tensor > 0.5).float()  # 二值化
        return image_tensor, mask_tensor, text


# 2. RF-DETR (加入 2D 空间位置编码)
class AdvancedRFDETR(nn.Module):
    def __init__(self, num_queries=50, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries

        # 本地化加载 BERT
        local_bert_path = "./models/bert-base-chinese"
        if not os.path.exists(local_bert_path) or not os.listdir(local_bert_path):
            print("从国内镜像补全 BERT 模型 ...")
            os.makedirs(local_bert_path, exist_ok=True)
            snapshot_download(
                repo_id="bert-base-chinese",
                local_dir=local_bert_path,
                local_dir_use_symlinks=False,
                resume_download=True,
                endpoint="https://hf-mirror.com"
            )
            print(" BERT 下载完成！")

        print(f"从本地加载 BERT: {local_bert_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(local_bert_path)
        self.text_encoder = AutoModel.from_pretrained(local_bert_path)
        self.text_proj = nn.Linear(768, hidden_dim)


        # 图像特征
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.conv_proj = nn.Conv2d(2048, hidden_dim, 1)

        # 二维相对位置编码
        self.row_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))
        self.col_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))

        # Transformer
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.transformer = nn.Transformer(
            d_model=hidden_dim, nhead=8, num_encoder_layers=4, num_decoder_layers=4, batch_first=True
        )

        # 预测头
        self.class_head = nn.Linear(hidden_dim, 2)
        self.bbox_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 4))
        self.mask_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, images, reasoning_texts):
        B = images.shape[0]
        device = images.device

        text_inputs = self.tokenizer(reasoning_texts, return_tensors="pt", padding=True, truncation=True,
                                     max_length=64).to(device)
        text_features = self.text_proj(self.text_encoder(**text_inputs).last_hidden_state)
        text_global = text_features.mean(dim=1).unsqueeze(1)

        img_features = self.backbone(images)
        H, W = img_features.shape[-2:]
        img_features = self.conv_proj(img_features)

        pos_x = self.col_embed[:W].unsqueeze(0).repeat(H, 1, 1)
        pos_y = self.row_embed[:H].unsqueeze(1).repeat(1, W, 1)
        pos_encoding = torch.cat([pos_y, pos_x], dim=-1).permute(2, 0, 1).unsqueeze(0).repeat(B, 1, 1, 1)

        img_seq = (img_features + pos_encoding).flatten(2).permute(0, 2, 1)

        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1) + text_global
        hs = self.transformer(src=img_seq, tgt=queries)

        outputs_class = self.class_head(hs)
        outputs_coord = self.bbox_head(hs).sigmoid()

        mask_embeddings = self.mask_proj(hs)
        outputs_mask = torch.einsum("bnc,bchw->bnhw", mask_embeddings, img_features)
        outputs_mask = F.interpolate(outputs_mask, size=images.shape[-2:], mode="bilinear", align_corners=False)

        return {"pred_logits": outputs_class, "pred_boxes": outputs_coord, "pred_masks": outputs_mask}

    def freeze_backbones(self):
        for param in self.backbone.parameters(): param.requires_grad = False
        for param in self.text_encoder.parameters(): param.requires_grad = False


# 3. 真实数据训练闭环
def train_real_data():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"开始在真实数据集上训练！使用设备: {device}")

    json_path = "waiting_room_reasoning_dataset/annotations.json"

    dataset = RealReasoningDataset(json_path=json_path, img_size=512)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    print(f"数据加载完成，共有 {len(dataset)} 个真实样本。")

    model = AdvancedRFDETR(num_queries=50).to(device)
    model.freeze_backbones()
    model.train()

    matcher = HungarianMatcher()
    criterion = SetCriterion(matcher).to(device)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    epochs = 80
    for epoch in range(epochs):
        epoch_loss = 0.0
        for step, (images, masks, texts) in enumerate(dataloader):
            images, masks = images.to(device), masks.to(device)

            targets = [{"labels": torch.tensor([1], dtype=torch.int64, device=device), "masks": masks[i]} for i in
                       range(images.shape[0])]
            outputs = model(images, texts)

            loss_dict = criterion(outputs, targets)
            loss = loss_dict['loss_ce'] * 1.0 + loss_dict['loss_mask'] * 5.0 + loss_dict['loss_dice'] * 2.0

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{epochs}] 平均 Loss: {epoch_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), "advanced_rfdetr_waiting_room.pth")
    print("真实场景模型训练完成 权重已保存。")


if __name__ == "__main__":
    train_real_data()
