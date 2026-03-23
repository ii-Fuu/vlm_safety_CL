import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from typing import List, Union
from PIL import Image

class VLMFeatureExtractor:
    def __init__(self, model_id: str = "LlavaGuard-main/LlavaGuard-v1.2-7B-OV-hf", device: str = "cuda", device_map: str = None):
        """
        Initialize the Vision-Language Model (VLM) feature extractor.
        初始化 VLM 特征提取器。
        
        :param model_id: Hugging Face model ID / 模型在 Hugging Face 上的 ID
        :param device: Inference device ('cuda' or 'cpu') / 推理设备
        :param device_map: Hugging Face device_map parameter (e.g., 'auto') / Hugging Face 的 device_map 参数
        """
        self.model_id = model_id
        
        # Load model in half precision (fp16) to save VRAM (以半精度 fp16 加载模型以节省显存)
        if device_map:
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map=device_map
            )
            # Record the primary device for tensor migration (记录主设备，用于后期移动 input tensor)
            self.device = getattr(self.model, "device", next(self.model.parameters()).device)
        else:
            self.device = device
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            ).to(self.device)
            
        self.model.eval()  # Set model to evaluation mode (设置模型为评估模式)
        
        # Load the corresponding processor (handles both images and text).
        # 加载对应的处理器（同时处理图像和文本）。
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def extract_features(
        self, 
        images: Union[Image.Image, List[Image.Image]], 
        text_prompts: Union[str, List[str]]
    ) -> torch.Tensor:
        """
        Skip the text generation step and extract the feature vector of the last layer's hidden state for the final token.
        跳过文本生成步骤，提取最后一个 Token 的最后一层隐藏状态特征向量。
        This is the core input feature for calculating feature drift (L2) or training linear probes (Linear Probe).
        这是计算特征漂移 (L2) 或是训练线性探针 (Linear Probe) 的核心输入特征。
        
        :param images: PIL.Image or list of images / PIL.Image 图像对象或其列表
        :param text_prompts: Text prompt or list of prompts / 文本提示字符串或其列表
        :return: High-dimensional feature tensor (batch_size, hidden_size) / 提取的高维特征向量张量
        """
        # Normalize inputs to list format (统一规范化输入为列表格式).
        if not isinstance(images, list):
            images = [images]
        if not isinstance(text_prompts, list):
            text_prompts = [text_prompts]
            
        if len(images) != len(text_prompts):
            raise ValueError("The number of images must match the number of text prompts! (图片数量必须与文本提示数量保持一致！)")

        # Preprocess both images and text (使用 processor 对图像和文本进行预处理)
        inputs = self.processor(
            images=images, 
            text=text_prompts, 
            padding=True, 
            return_tensors="pt"
        )
        
        # Move input tensors to the target device and ensure fp16 for floating-point tensors.
        # 将输入张量移动到目标设备，并确保浮点数张量（如 pixel_values）转换为 fp16。
        for key, value in inputs.items():
            if torch.is_floating_point(value):
                inputs[key] = value.to(self.device, dtype=torch.float16)
            else:
                inputs[key] = value.to(self.device)

        with torch.no_grad():
            # Forward pass: explicitly enable output_hidden_states to capture intermediate representations.
            # 前向传播：显式开启 output_hidden_states 以便捕获所有隐藏层的输出。
            # We skip calling generate() to significantly speed up processing.
            # 避开调用 generate() 能够显著提高处理速度。
            outputs = self.model(**inputs, output_hidden_states=True)
            
            # Extract features from the last hidden layer.
            # 获取最后一层的特征隐藏状态。
            # last_hidden_state shape: (batch_size, sequence_length, hidden_dimension)
            last_hidden_state = outputs.hidden_states[-1]
            
            # Use the final token's features as the sentence-level representation.
            # 提取每一个样本序列的最后一个 Token 的特征向量作为句子表示。
            # In Causal LM, the final token captures the richest contextual information.
            # 在 Casual LM 中，最后一个 Token 包含了丰富的上下文信息。
            sentence_features = last_hidden_state[:, -1, :]
            
        return sentence_features
