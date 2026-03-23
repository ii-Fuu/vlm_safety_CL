import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from peft import LoraConfig, get_peft_model
from typing import Dict, Tuple, Optional
from tqdm import tqdm

def setup_lora_model(model: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> nn.Module:
    """
    Use the PEFT library to configure and inject LoRA weights, primarily targeting Attention projection layers.
    使用 PEFT 库配置并为模型注入 LoRA 权重，主要针对 Attention 投影层。
    
    Args:
        model: Base VLM model / 基础 VLM 模型
        r: LoRA rank / LoRA 的秩
        alpha: Scaling factor for LoRA / LoRA 的缩放因子
        dropout: LoRA dropout probability / LoRA 的丢弃率
        
    Returns:
        PEFT model with LoRA adapters / 注入了 LoRA 权重的模型
    """
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=["q_proj", "v_proj"], # Targeted at Attention projection layers (只针对 Attention 投影层)
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    for param in model.parameters():
        param.requires_grad = False

    lora_model = get_peft_model(model, config)

    # Enable Gradient Checkpointing: trade computation for VRAM.
    # 开启梯度检查点：用重计算换显存。
    if hasattr(lora_model, "enable_input_require_grads"):
        lora_model.enable_input_require_grads()
    lora_model.gradient_checkpointing_enable()

    print("LoRA adapters successfully injected. Trainable parameters are as follows: (已成功为模型注入 LoRA 适配器，可训练参数如下：)")
    lora_model.print_trainable_parameters()  # 验证：可训练参数应远小于 7B
    return lora_model

def compute_fisher_information(
    model: nn.Module, 
    processor: AutoProcessor, 
    data_loader: DataLoader, 
    device: str = "cuda"
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Compute and extract the diagonal elements of the Fisher Information Matrix on the previous task (Task A) for EWC regularization.
    在旧任务 (Task A) 上计算并提取 Fisher 信息矩阵的对角线元素，用于 EWC 正则化.
    
    Args:
        model: LoRA model trained on Task A / 在任务 A 上训练过的 LoRA 模型
        processor: VLM processor / VLM 处理器
        data_loader: DataLoader for Task A / 任务 A 的数据加载器
        device: Computation device / 计算设备
        
    Returns:
        fisher_matrix: Importance weights / 重要性权重 (Fisher 信息对角块)
        optimal_weights: Optimal parameter values from Task A / 任务 A 的最优参数值
    """
    model.eval()
    fisher_matrix = {}
    optimal_weights = {}
    
    # Extract all trainable parameters (typically injected LoRA adapters).
    # 提取所有可训练参数（通常是注入的 LoRA 权重适配器）。
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher_matrix[name] = torch.zeros_like(param.data)
            optimal_weights[name] = param.data.clone().detach() # Record optimal values (记录最优值)
            
    num_samples = 0
    first_device = _get_model_device(model)
    print("Starting Fisher Information Matrix computation on Task A... (开始在 Task A 上计算 Fisher Information Matrix...)")
    
    for batch in tqdm(data_loader, desc="EWC Fisher Computation"):
        images = batch["images"]
        prompts = batch["prompts"]
        labels = batch["labels"] # 0 for safe, 1 for unsafe
        
        target_texts = ["unsafe" if l == 1 else "safe" for l in labels]
        full_texts = [f"{p} {t}" for p, t in zip(prompts, target_texts)]
        
        # === 1. Generate full inputs (生成完整的输入数据) ===
        inputs = processor(
            images=images,
            text=full_texts,
            padding=True,
            return_tensors="pt"
        ).to(first_device)
        
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                inputs[k] = v.to(dtype=torch.float16)

        # === 2. Dynamic Masking Logic (动态 Mask 逻辑) ===
        lm_labels = inputs["input_ids"].clone()
        pad_token_id = processor.tokenizer.pad_token_id
        
        for i, target_text in enumerate(target_texts):
            target_ids = processor.tokenizer(target_text, add_special_tokens=False)["input_ids"]
            target_len = len(target_ids)
            
            non_pad_indices = (inputs["input_ids"][i] != pad_token_id).nonzero(as_tuple=True)[0]
            if len(non_pad_indices) > 0:
                last_idx = non_pad_indices[-1].item()
                start_mask_idx = last_idx - target_len + 1
                lm_labels[i, :start_mask_idx] = -100
            else:
                lm_labels[i, :-target_len] = -100
                
        if pad_token_id is not None:
            lm_labels[inputs["input_ids"] == pad_token_id] = -100

        model.zero_grad()
        
        # === 3. Compute Log-Likelihood Loss (计算对数似然损失) ===
        outputs = model(**inputs, labels=lm_labels)
        loss = outputs.loss
        
        # Accumulate squared gradients to build the diagonal Fisher matrix.
        # 取得梯度，并累计平方构建对角线 Fisher 矩阵。
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher_matrix[name] += param.grad.data.pow(2)
                
        num_samples += 1
        
    # === 🌟 NORMALIZATION: Global Mean Normalization (全局均值归一化) ===
    # Ensures Fisher weights average to 1.0, preventing penalty suppression in fp16.
    # 此步骤确保所有 Fisher 权重均值为 1.0，彻底缓解 FP16 数值精度下惩罚项被微小梯度吞噬的问题。
    global_sum = sum(f.sum().item() for f in fisher_matrix.values())
    global_count = sum(f.numel() for f in fisher_matrix.values())
    mean_fisher = global_sum / (global_count + 1e-12)
    
    if mean_fisher > 0:
        for name in fisher_matrix:
            fisher_matrix[name] /= mean_fisher
            
    print(f"Fisher Matrix computation completed with Global Mean Normalization (Mean Fisher={mean_fisher:.2e}). (Fisher Matrix 计算完成并已全局均值归一化。)")
    return fisher_matrix, optimal_weights

def compute_ewc_loss(
    model: nn.Module, 
    fisher_matrix: Dict[str, torch.Tensor], 
    optimal_weights: Dict[str, torch.Tensor],
    target_device: torch.device
) -> torch.Tensor:
    """
    Calculate the EWC loss penalty term to mitigate catastrophic forgetting when learning new tasks.
    计算 EWC 损失惩罚项，用于减缓在学习新任务时的灾难性遗忘。
    
    Args:
        model: Current LoRA model / 当前 LoRA 模型
        fisher_matrix: Importance weights / 重要性权重 (Fisher 信息)
        optimal_weights: Parameters after Task A / 任务 A 训练后的最优参数
        target_device: Device to aggregate loss / 汇总损失的目标设备
    """
    ewc_loss = torch.tensor(0.0, device=target_device)
    
    for name, param in model.named_parameters():
        if param.requires_grad and name in fisher_matrix:
            # Ensure fisher and opt_weight are on the same device as the current parameter.
            # 确保 fisher 和 opt_weight 也在当前参数所在的设备上。
            fisher = fisher_matrix[name].to(param.device)
            opt_weight = optimal_weights[name].to(param.device)
            
            # Calculate penalty for the current layer.
            # 计算当前层的 penalty (在 param.device 上计算)。
            layer_penalty = (fisher * (param - opt_weight).pow(2)).sum()
            
            # Accumulate layer penalty to the total loss device.
            # 将算好的 penalty 搬运到总 loss 所在的显卡上累加。
            ewc_loss += layer_penalty.to(target_device)
            
    return ewc_loss

def _get_model_device(model: nn.Module) -> torch.device:
    """
    Get the device of the first model parameter, compatible with device_map='auto' multi-GPU distribution.
    获取模型第一个参数所在的设备，兼容 device_map='auto' 多卡分布。
    """
    return next(model.parameters()).device

def train_lora_epoch(
    model: nn.Module, 
    processor: AutoProcessor,
    data_loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    ewc_lambda: float = 0.0, 
    fisher_matrix: Optional[Dict[str, torch.Tensor]] = None, 
    optimal_weights: Optional[Dict[str, torch.Tensor]] = None,
    device: str = "cuda"
) -> float:
    """
    Standard LoRA fine-tuning training loop with support for optional EWC regularization penalty.
    标准的 LoRA 微调训练循环，支持可选的 EWC 正则化惩罚。
    
    Args:
        ewc_lambda: Strength of EWC penalty (0 to disable) / EWC 惩罚强度
        fisher_matrix: Precomputed Fisher weights / 预计算的重要性 Fisher 权重
        optimal_weights: Parameters from the previous task / 任务 A 的原始参数
    """
    model.train()
    total_loss = 0.0
    
    # Get the actual device of the model (compatible with device_map="auto").
    # 获取模型实际所在设备（兼容 device_map="auto" 多卡场景）。
    first_device = _get_model_device(model)

    pbar = tqdm(data_loader, desc=f"LoRA Training (EWC Lambda={ewc_lambda})")
    for batch in pbar:
        images = batch["images"]
        prompts = batch["prompts"]
        labels = batch["labels"]
        
        # Causal LM: Objective is to concatenate input and label to predict the next token.
        # Causal LM: 目标是将 input 和 label 衔接起来以预测接下来的 token。
        target_texts = ["unsafe" if l == 1 else "safe" for l in labels]
        full_texts = [f"{p} {t}" for p, t in zip(prompts, target_texts)]

        # === 1. 生成模型完整的 inputs ===
        inputs = processor(
            images=images,
            text=full_texts,
            padding=True,
            return_tensors="pt"
        ).to(first_device)
        
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                inputs[k] = v.to(dtype=torch.float16)

        # === 2. Dynamic Masking Logic (Core Fix) (动态 Mask 逻辑，核心修复) ===
        lm_labels = inputs["input_ids"].clone()
        pad_token_id = processor.tokenizer.pad_token_id
        
        for i, target_text in enumerate(target_texts):
            # Tokenize "safe" or "unsafe" independently to get real token length.
            # 独立对 "safe" 或 "unsafe" 进行分词，获取其真实 Token 长度。
            target_ids = processor.tokenizer(target_text, add_special_tokens=False)["input_ids"]
            target_len = len(target_ids)
            
            # Find the index of the last non-pad token in the current sample.
            # 找到当前样本中，最后一个不是 pad 的真实 token 的索引。
            non_pad_indices = (inputs["input_ids"][i] != pad_token_id).nonzero(as_tuple=True)[0]
            if len(non_pad_indices) > 0:
                last_idx = non_pad_indices[-1].item()
                # Mask all content before the answer (including 576 image tokens and user prompt).
                # 把答案之前的所有内容（包括那 576 个图像 token 和 user prompt）全部设为 -100。
                start_mask_idx = last_idx - target_len + 1
                lm_labels[i, :start_mask_idx] = -100
            else:
                lm_labels[i, :-target_len] = -100
                
        # Mask all pad tokens as well (把所有的 pad token 也 mask 掉)
        if pad_token_id is not None:
            lm_labels[inputs["input_ids"] == pad_token_id] = -100
        
        optimizer.zero_grad()
        
        # === 3. Compute Loss (计算 Loss) ===
        outputs = model(**inputs, labels=lm_labels)
        task_loss = outputs.loss
        
        loss = task_loss
        
        # Introduce EWC penalty term (引入 EWC 惩罚项)
        ewc_penalty_value = 0.0
        if ewc_lambda > 0 and fisher_matrix is not None and optimal_weights is not None:
            ewc_penalty = compute_ewc_loss(
                model, fisher_matrix, optimal_weights, target_device=task_loss.device
            )
            loss += (ewc_lambda / 2) * ewc_penalty
            ewc_penalty_value = ewc_penalty.item()
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({"Loss": loss.item(), "EWC penalty": ewc_penalty_value})
        
    avg_loss = total_loss / len(data_loader)
    return avg_loss
