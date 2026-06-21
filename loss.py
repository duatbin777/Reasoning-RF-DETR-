import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def dice_loss(inputs, targets, num_boxes):
    """
    计算 Dice Loss，专门用于优化分割掩码
    inputs: 预测的mask [N, H, W] (未经过sigmoid)
    targets: 真实的mask [N, H, W] (0或1)
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)  # 展平为 [N, H*W]
    targets = targets.flatten(1)

    numerator = 2 * (inputs * targets).sum(1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)  # +1 是平滑项，防止除以0
    return loss.sum() / num_boxes


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    """用于分类的 Focal Loss，解决背景太多导致的正负样本极度不平衡"""
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


class HungarianMatcher(nn.Module):
    """
    匈牙利匹配器：用于在 50 个预测结果中，找到与真实 Mask 最匹配的那一个
    """

    def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # 获取预测的类别和Mask
        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [batch_size * num_queries, num_classes]
        out_mask = outputs["pred_masks"].flatten(0, 1)  # [batch_size * num_queries, H, W]

        # 获取真实的类别和Mask (这里假定每张图只有1个目标，类别ID为1)
        tgt_ids = torch.cat([v["labels"] for v in targets])  # [num_total_targets]
        tgt_mask = torch.cat([v["masks"] for v in targets])  # [num_total_targets, H, W]

        # 1. 计算类别代价 (Class Cost)
        cost_class = -out_prob[:, tgt_ids]

        # 2. 计算 Mask 代价 (BCE Cost)
        # 为了加速计算，对 Mask 进行下采样降维
        out_mask_down = F.interpolate(out_mask.unsqueeze(1), size=(128, 128), mode="bilinear",
                                      align_corners=False).squeeze(1)
        tgt_mask_down = F.interpolate(tgt_mask.unsqueeze(1).float(), size=(128, 128), mode="nearest").squeeze(1)

        out_mask_flat = out_mask_down.flatten(1)  # [batch_size * num_queries, 128*128]
        tgt_mask_flat = tgt_mask_down.flatten(1)  # [num_total_targets, 128*128]

        # BCE 代价 (使用 pos_weight 处理不平衡)
        cost_mask = F.binary_cross_entropy_with_logits(
            out_mask_flat.unsqueeze(1).expand(-1, tgt_mask_flat.shape[0], -1),
            tgt_mask_flat.unsqueeze(0).expand(out_mask_flat.shape[0], -1, -1),
            reduction="none"
        ).mean(-1)

        # 3. 计算 Dice 代价
        out_mask_sig = out_mask_flat.sigmoid()
        numerator = 2 * torch.matmul(out_mask_sig, tgt_mask_flat.t())
        denominator = out_mask_sig.sum(-1).unsqueeze(1) + tgt_mask_flat.sum(-1).unsqueeze(0)
        cost_dice = 1 - (numerator + 1) / (denominator + 1)

        # 4. 汇总总代价矩阵
        C = self.cost_class * cost_class + self.cost_mask * cost_mask + self.cost_dice * cost_dice
        C = C.view(bs, num_queries, -1).cpu()

        # 5. 使用匈牙利算法找出最优匹配
        sizes = [len(v["masks"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]

        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


class SetCriterion(nn.Module):
    """
    计算最终损失的类
    基于匹配器的结果，计算命中目标的 Loss，和其余背景的 Loss
    """

    def __init__(self, matcher):
        super().__init__()
        self.matcher = matcher
        # 类别0是背景，类别1是前景目标
        empty_weight = torch.ones(2)
        empty_weight[0] = 0.1  # 降低背景类的惩罚权重，防止网络全预测成背景
        self.register_buffer("empty_weight", empty_weight)

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def forward(self, outputs, targets):
        """
        outputs: 模型的输出字典 (pred_logits, pred_masks)
        targets: 真实标签列表，例如 [{'labels': tensor([1]), 'masks': tensor([1, H, W])}, ...]
        """
        # 1. 获取匹配索引
        indices = self.matcher(outputs, targets)
        idx = self._get_src_permutation_idx(indices)

        # 2. 计算分类损失 (Cross Entropy)
        pred_logits = outputs["pred_logits"]
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(pred_logits.shape[:2], 0, dtype=torch.int64, device=pred_logits.device)  # 默认全是背景(0)
        target_classes[idx] = target_classes_o  # 把匹配到的位置标为前景(1)

        loss_ce = F.cross_entropy(pred_logits.transpose(1, 2), target_classes, self.empty_weight)

        # 3. 计算 Mask 损失 (仅对匹配到的 Query 计算)
        src_masks = outputs["pred_masks"][idx]  # 提取命中的预测 Mask
        target_masks = torch.cat([t["masks"][i] for t, (_, i) in zip(targets, indices)]).to(
            src_masks.device)  # 提取真实的 Mask

        num_boxes = src_masks.shape[0]
        if num_boxes == 0:
            loss_mask = src_masks.sum() * 0  # 防止报错
            loss_dice = src_masks.sum() * 0
        else:
            # 缩放真实Mask到特征图大小，以对齐计算
            target_masks = F.interpolate(target_masks.unsqueeze(1).float(), size=src_masks.shape[-2:],
                                         mode="nearest").squeeze(1)

            loss_mask = F.binary_cross_entropy_with_logits(src_masks, target_masks, reduction="mean")
            loss_dice = dice_loss(src_masks, target_masks, num_boxes)

        losses = {
            "loss_ce": loss_ce,
            "loss_mask": loss_mask,
            "loss_dice": loss_dice
        }
        return losses
