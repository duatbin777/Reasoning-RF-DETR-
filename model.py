import os
import warnings
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import AutoTokenizer, AutoModel
import transformers

transformers.logging.set_verbosity_error()

class RFDETRSegmentation(nn.Module):
    def __init__(self, num_queries=50, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries

        # 1. 文本编码器
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
        self.text_encoder = AutoModel.from_pretrained("bert-base-chinese")
        self.text_proj = nn.Linear(768, hidden_dim)

        # 2. 图像骨干网络 (ResNet50)
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.conv_proj = nn.Conv2d(2048, hidden_dim, 1)

        # 3. Transformer
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.transformer = nn.Transformer(
            d_model=hidden_dim, nhead=8, num_encoder_layers=4, num_decoder_layers=4, batch_first=True
        )

        # 4. 预测头
        self.class_head = nn.Linear(hidden_dim, 2)
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 4)
        )

        # 5. Mask Head
        self.mask_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, images, reasoning_texts):
        B = images.shape[0]
        device = images.device

        text_inputs = self.tokenizer(reasoning_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        text_features = self.text_encoder(**text_inputs).last_hidden_state
        text_features = self.text_proj(text_features)
        text_global = text_features.mean(dim=1).unsqueeze(1)

        img_features = self.backbone(images)
        img_features = self.conv_proj(img_features)
        img_seq = img_features.flatten(2).permute(0, 2, 1)

        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        queries = queries + text_global

        hs = self.transformer(src=img_seq, tgt=queries)

        outputs_class = self.class_head(hs)
        outputs_coord = self.bbox_head(hs).sigmoid()

        mask_embeddings = self.mask_proj(hs)
        outputs_mask = torch.einsum("bnc,bchw->bnhw", mask_embeddings, img_features)
        outputs_mask = F.interpolate(outputs_mask, size=images.shape[-2:], mode="bilinear", align_corners=False)

        return {
            "pred_logits": outputs_class,
            "pred_boxes": outputs_coord,
            "pred_masks": outputs_mask
        }

    def freeze_backbones(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        print("已冻结 ResNet50 和 BERT 的参数。")
