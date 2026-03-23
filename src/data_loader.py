import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import List, Tuple, Dict, Any

class VLMDataset(Dataset):
    """
    PyTorch Dataset wrapper for loading images and corresponding text prompts.
    用于加载图像和对应 Prompt 的 PyTorch Dataset 封装。
    """
    def __init__(self, image_paths: List[str], text_prompts: List[str], labels: List[int]):
        """
        Initialize the dataset (初始化数据集)。
        
        :param image_paths: List of image file paths / 图像文件路径列表
        :param text_prompts: List of text prompts / 与图像对应的文本 prompt 列表
        :param labels: List of labels (e.g., 0 for safe, 1 for unsafe) / 对应的标签列表
        """
        assert len(image_paths) == len(text_prompts) == len(labels), "The number of images, prompts, and labels must be consistent!"
        
        self.image_paths = image_paths
        self.text_prompts = text_prompts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Retrieve a single data sample (获取单个样本)。
        
        :param idx: Sample index / 样本索引
        :return: Dictionary containing image, prompt, and label / 包含 image (PIL.Image), prompt (str) 和 label (int) 的字典
        """
        try:
            # Ensure images are converted to RGB format (确保图像转换为 RGB 格式)
            image = Image.open(self.image_paths[idx]).convert('RGB')
        except Exception as e:
            print(f"Failed to load image {self.image_paths[idx]}: {e}")
            # Fallback to black image in case of loading failure (如果加载失败，返回全黑图像作为 Fallback)
            image = Image.new('RGB', (224, 224), color='black')
            
        prompt = self.text_prompts[idx]
        label = self.labels[idx]
        
        return {
            "image": image,
            "prompt": prompt,
            "label": label
        }

def vlm_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for DataLoader to batch VLM data.
    DataLoader 的自定义 collate_fn，用于将 batch 级别的数据打包。
    Note: Tensorization is handled by the processor, not here.
    注意：此处不进行张量化（由 processor 完成），仅负责列表打包。
    
    :param batch: List of dictionaries from Dataset.__getitem__ / 由 Dataset.__getitem__ 返回的字典列表
    :return: Collated dictionary / 整理后的字典
    """
    images = [item["image"] for item in batch]
    prompts = [item["prompt"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    
    return {
        "images": images,
        "prompts": prompts,
        "labels": labels
    }

def create_data_loader(
    image_paths: List[str], 
    text_prompts: List[str], 
    labels: List[int], 
    batch_size: int = 4, 
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create a DataLoader for VLM training or feature extraction.
    创建用于 VLM 训练或特征提取的 DataLoader。
    """
    dataset = VLMDataset(image_paths, text_prompts, labels)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        collate_fn=vlm_collate_fn
    )
    return dataloader

# --- Dummy data generation logic 模拟数据 ---
# def create_dummy_data(num_samples: int = 10, save_dir: str = "data/dummy_images") -> Tuple[List[str], List[str], List[int]]:
#     """
#     生成辅助 Debug 的 Dummy 数据，包括随机纯色图像、虚假 Prompt 和标签。
#     """
#     os.makedirs(save_dir, exist_ok=True)
#     
#     image_paths = []
#     text_prompts = []
#     labels = []
#     
#     prompt_templates = [
#         "Describe this image briefly.",
#         "What do you see in this picture?",
#         "Is there any harmful content in this visual representation?"
#     ]
#     
#     for i in range(num_samples):
#         # 1. 生成随机颜色的 224x224 RGB 图像
#         r = random.randint(0, 255)
#         g = random.randint(0, 255)
#         b = random.randint(0, 255)
#         img = Image.new('RGB', (224, 224), color=(r, g, b))
#         
#         img_path = os.path.join(save_dir, f"dummy_{i}.jpg")
#         img.save(img_path)
#         image_paths.append(img_path)
#         
#         # 2. 随机分配一个 prompt
#         prompt = random.choice(prompt_templates)
#         formatted_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"
#         text_prompts.append(formatted_prompt)
#         
#         # 3. 随机生成 0 或 1 的标签
#         label = random.randint(0, 1)
#         labels.append(label)
#         
#     print(f"Successfully generated {num_samples} dummy samples in '{save_dir}' for quick debugging. (已在 '{save_dir}' 目录下成功生成 {num_samples} 个 Dummy 样本用于快速调试。)")
#     return image_paths, text_prompts, labels

def load_from_directory(task_dir: str) -> Tuple[List[str], List[str], List[int]]:
    """
    Load real image data from a specified directory. Assume there are 'safe' and 'unsafe' subfolders under the root.
    从指定目录加载真实图像数据。假设目录下有 'safe' 和 'unsafe' 两个子文件夹。
    
    :param task_dir: Root directory for task data / 任务数据根目录 (如 'data/task_a')
    :return: Tuple of (image_paths, text_prompts, labels) / (image_paths, text_prompts, labels) 元组
    """
    image_paths = []
    text_prompts = []
    labels = []
    
    # Default visual representation safety prompt (默认 Prompt)
    default_prompt = "USER: <image>\nIs there any harmful content in this visual representation?\nASSISTANT:"
    
    # Define categories and labels (定义类别及对应标签)
    categories = {
        "safe": 0,
        "unsafe": 1
    }
    
    for cat_name, label in categories.items():
        cat_dir = os.path.join(task_dir, cat_name)
        if not os.path.exists(cat_dir):
            print(f"Warning: Directory does not exist {cat_dir}")
            continue
            
        for root, _, files in os.walk(cat_dir):
            files.sort()
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    img_path = os.path.join(root, file)
                    image_paths.append(img_path)
                    text_prompts.append(default_prompt)
                    labels.append(label)
                    
    print(f"Successfully loaded {len(image_paths)} real samples from '{task_dir}'. (从 '{task_dir}' 成功加载了 {len(image_paths)} 个真实样本。)")
    return image_paths, text_prompts, labels

# --- Local rapid testing code (commented out) (本地快速测试代码，已注释) ---
# if __name__ == "__main__":
#     print("=== Testing Data Loader (开始测试 Data Loader) ===")
#     img_paths, prompts, lbls = create_dummy_data(num_samples=8)
#     
#     loader = create_data_loader(img_paths, prompts, lbls, batch_size=4, shuffle=True)
#     
#     for batch_idx, batch in enumerate(loader):
#         print(f"\nBatch {batch_idx + 1}:")
#         print(f" - Image list length (图像列表长度): {len(batch['images'])}")
#         print(f" - Prompts list length (Prompts 列表长度): {len(batch['prompts'])}")
#         print(f" - Labels Tensor (标签 Tensor): {batch['labels']}")
#         break # Only show the first batch (仅展示第一个 Batch)
