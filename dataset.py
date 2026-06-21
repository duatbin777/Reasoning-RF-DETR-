#要把硬盘里的图片和文本喂给显卡，必须经过 torch.utils.data.Dataset。
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


class ReasoningSegDataset(Dataset):
    def __init__(self, json_path, img_size=512):
        """
        json_path: 标注文件的路径
        img_size: 统一缩放的尺寸
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            self.annotations = json.load(f)

        self.img_size = img_size

        # 图片的预处理：缩放 -> 转为Tensor -> 归一化 (ImageNet标准)
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Mask的预处理：缩放 -> 转为Tensor (不需要归一化，只有0和1)
        self.mask_transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        anno = self.annotations[idx]

        # 1. 读取原图 (RGB)
        img_path = anno['image_path']
        image = Image.open(img_path).convert('RGB')

        # 2. 读取 Mask (L 表示灰度图)
        mask_path = anno['mask_path']
        mask = Image.open(mask_path).convert('L')

        # 3. 读取文本
        text = anno['text']

        # 4. 应用变换
        image_tensor = self.img_transform(image)
        mask_tensor = self.mask_transform(mask)

        # 确保 mask_tensor 的值是 0 或 1 (原本是0或255，ToTensor会将其转为0-1)
        mask_tensor = (mask_tensor > 0.5).float()

        return image_tensor, mask_tensor, text
