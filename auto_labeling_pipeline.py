import os
import cv2
import json
import torch
import base64
import numpy as np
from PIL import Image
from tqdm import tqdm
from openai import OpenAI
from huggingface_hub import snapshot_download
import warnings

warnings.filterwarnings("ignore")

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from segment_anything import sam_model_registry, SamPredictor

class AutoLabelingPipeline:
    def __init__(self, api_key, base_url, sam_checkpoint="weights/sam_vit_h_4b8939.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"初始化自动化打标签流水线，使用设备: {self.device}")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = "gpt-4o"

        print("正在加载 Grounding DINO...")
        local_dino_path = "./models/grounding-dino-base"

        if not os.path.exists(local_dino_path) or not os.listdir(local_dino_path):
            print(f"首次运行，正在从国内镜像下载模型...")
            os.makedirs(local_dino_path, exist_ok=True)
            snapshot_download(
                repo_id="IDEA-Research/grounding-dino-base",
                local_dir=local_dino_path,
                local_dir_use_symlinks=False,
                resume_download=True,
                tqdm_class=tqdm,
                endpoint="https://hf-mirror.com"
            )

        self.dino_processor = AutoProcessor.from_pretrained(local_dino_path)
        self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(local_dino_path).to(self.device)

        print("正在加载 SAM (Segment Anything)...")
        sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
        sam.to(device=self.device)
        self.sam_predictor = SamPredictor(sam)

    def encode_image(self, image_path):
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def step1_mllm_reasoning(self, image_path, reasoning_prompt):
        base64_image = self.encode_image(image_path)

        system_prompt = """
        你是一个冰冷的视觉实体提取机器。用户会给你图和任务。
        【强制规则】：
        1. 只能输出极短的英文名词短语！
        2. 如果你认为图里没有符合的物体，或者无法判断，请严格只输出一个单词："None"
        3. 绝对不要输出任何完整的句子（如 I am unable to, The image shows 等）。
        正确示例："blue sofa, wooden table"
        错误示例："I can see a blue sofa and a wooden table."
        """

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": f"推理任务：{reasoning_prompt}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]}
            ],
            temperature=0.1
        )
        entities_str = response.choices[0].message.content.strip()
        print(f"MLLM 思考结果: {entities_str}")

        # 防杠精机制：过滤大模型的废话
        lower_str = entities_str.lower()
        if "none" in lower_str or "unable" in lower_str or "cannot" in lower_str or len(entities_str.split()) > 15:
            print("MLLM 无法识别或未按格式输出，跳过该指令。")
            return ""

        return entities_str.replace(",", ".") + "."

    def step2_grounding_dino(self, image_path, text_prompt, box_threshold=0.35, text_threshold=0.25):
        image = Image.open(image_path).convert("RGB")
        inputs = self.dino_processor(images=image, text=text_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.dino_model(**inputs)

        # 修复 Bug：去掉 box_threshold 参数，使用通用写法后手动过滤
        try:
            results = self.dino_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]]
            )[0]
            boxes = results["boxes"].cpu().numpy()
            scores = results["scores"].cpu().numpy()
            labels = results["labels"]
        except TypeError:
            # 兼容老版本的 transformers 库
            results = self.dino_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                target_sizes=[image.size[::-1]]
            )[0]
            # 手动执行阈值过滤
            keep_idx = results["scores"] > box_threshold
            boxes = results["boxes"][keep_idx].cpu().numpy()
            scores = results["scores"][keep_idx].cpu().numpy()
            labels = [results["labels"][i] for i, keep in enumerate(keep_idx) if keep]

        print(f" DINO 找到 {len(boxes)} 个目标框。")
        return boxes, scores, labels, image

    def step3_sam_segmentation(self, image_rgb, boxes):
        if len(boxes) == 0:
            return []

        image_np = np.array(image_rgb)
        self.sam_predictor.set_image(image_np)

        input_boxes = torch.tensor(boxes, device=self.sam_predictor.device)
        transformed_boxes = self.sam_predictor.transform.apply_boxes_torch(input_boxes, image_np.shape[:2])

        masks, _, _ = self.sam_predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False
        )

        final_masks = masks.squeeze(1).cpu().numpy()
        print(f"SAM 成功生成 {len(final_masks)} 个高精度 Mask。")
        return final_masks

    def process_dataset(self, image_dir, output_dir, reasoning_prompts):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "masks"), exist_ok=True)

        dataset_annotations = []
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        print(f"开始处理数据集，共 {len(image_files)} 张图片...")

        for img_idx, img_name in enumerate(tqdm(image_files)):
            img_path = os.path.join(image_dir, img_name)

            for prompt_idx, prompt in enumerate(reasoning_prompts):
                print(f"\n处理 [{img_name}] - 指令: {prompt}")
                try:
                    dino_prompt = self.step1_mllm_reasoning(img_path, prompt)

                    if not dino_prompt:
                        continue

                    boxes, scores, _, image_rgb = self.step2_grounding_dino(img_path, dino_prompt)

                    if len(boxes) == 0:
                        continue

                    masks = self.step3_sam_segmentation(image_rgb, boxes)

                    if len(masks) == 0:
                        continue

                    new_img_name = f"img_{img_idx:04d}.jpg"
                    new_img_path = os.path.join(output_dir, "images", new_img_name)
                    if not os.path.exists(new_img_path):
                        image_rgb.save(new_img_path)

                    combined_mask = np.zeros(masks[0].shape, dtype=np.uint8)
                    for mask in masks:
                        combined_mask[mask] = 255

                    mask_name = f"mask_{img_idx:04d}_p{prompt_idx}.png"
                    mask_path = os.path.join(output_dir, "masks", mask_name)
                    cv2.imwrite(mask_path, combined_mask)

                    dataset_annotations.append({
                        "image_path": new_img_path,
                        "mask_path": mask_path,
                        "text": prompt,
                        "mllm_visual_prompt": dino_prompt,
                        "bboxes": boxes.tolist()
                    })

                except Exception as e:
                    print(f"处理 {img_name} 时发生错误: {e}")
                    continue

        with open(os.path.join(output_dir, "annotations.json"), "w", encoding="utf-8") as f:
            json.dump(dataset_annotations, f, ensure_ascii=False, indent=4)

        print(f"数据集生成完毕 成功打标 {len(dataset_annotations)} 条数据，保存在 {output_dir}/ 目录下。")


if __name__ == "__main__":
    API_KEY = "your-api-key-here"
    BASE_URL = "your-api-base-url-here"

    pipeline = AutoLabelingPipeline(api_key=API_KEY, base_url=BASE_URL)

    INPUT_IMAGE_DIR = "raw_waiting_room_photos/"
    OUTPUT_DATASET_DIR = "waiting_room_reasoning_dataset/"

    reasoning_tasks = [
        "分割出所有可以移动的软装家具（用来把它们一键消除，看空房间的效果）",
        "找出所有的承重墙和不可拆卸的结构",
        "标出房间内下午会被阳光直射的地板区域（用来决定哪里放怕晒的植物）"
    ]

    pipeline.process_dataset(
        image_dir=INPUT_IMAGE_DIR,
        output_dir=OUTPUT_DATASET_DIR,
        reasoning_prompts=reasoning_tasks
    )
