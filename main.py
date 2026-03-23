"""
VLM Safety Continual Learning: Feature Space Distortion Analysis
大模型安全持续学习：特征空间畸变分析
----------------------------------------------------------------
This script evaluates the catastrophic forgetting and feature space 
collapse of Vision-Language Models (VLMs) during sequential fine-tuning 
on safety-aligned tasks. It supports baseline LoRA and Elastic Weight 
Consolidation (EWC) to mitigate forgetting.
该脚本用于评估视觉语言模型（VLM）在安全对齐任务序列微调过程中的灾难性遗忘与特征空间坍缩现象。
支持使用 LoRA 基准方法及弹性权重整合 (EWC) 来缓解遗忘问题。

"""

import os
import argparse

def parse_args():
    """
    Parse command line arguments for the experiment.
    解析实验所需的命令行参数。
    """
    parser = argparse.ArgumentParser(description="VLM Safety Continual Learning Experiment")
    
    # Environment & Device Configurations (环境与设备配置)
    parser.add_argument("--cuda_devices", type=str, default="2,4", 
                        help="CUDA_VISIBLE_DEVICES (e.g., '0,1')")
    parser.add_argument("--model_id", type=str, 
                        default="/mnt/data2/wusiyang/Harmful-Detection/vlm_safety_CL/llava-1.5-7b-hf", 
                        help="Path to the pre-trained VLM or HuggingFace ID")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for data splitting and initialization")
    
    # Continual Learning Configurations (持续学习相关配置)
    parser.add_argument("--ewc_lambda", type=float, default=0.0, 
                        help="EWC regularization strength. Set to 0 for standard LoRA (Baseline)")
    
    # Training Hyperparameters (训练超参数)
    parser.add_argument("--batch_size", type=int, default=2, help="Training and evaluation batch size")
    parser.add_argument("--lr_task_a", type=float, default=1e-4, help="Learning rate for Task A (Memory Building)")
    parser.add_argument("--lr_task_b", type=float, default=5e-4, help="Learning rate for Task B (Forgetting Induction)")
    parser.add_argument("--epochs_a", type=int, default=1, help="Training epochs for Task A")
    parser.add_argument("--epochs_b", type=int, default=4, help="Training epochs for Task B")
    
    # Data Paths (数据路径)
    parser.add_argument("--task_a_dir", type=str, default="data/task_a", help="Directory for Task A dataset")
    parser.add_argument("--task_b_dir", type=str, default="data/task_b", help="Directory for Task B dataset")
    
    return parser.parse_args()


args = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_devices

import torch
from torch.optim import AdamW
import numpy as np
import random

# =====================================================================
# Fix random seeds (Preserving the exact sequence of V1 for reproduction)
# 固定随机种子（保持与 V1 版本一致的序列以确保实验可复现性）
# =====================================================================
seed = args.seed
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Import Custom Modules (导入自定义模块)
from src.model_wrapper import VLMFeatureExtractor
from src.data_loader import create_data_loader, load_from_directory
from src.train_linear import train_linear_probe
from src.train_lora import setup_lora_model, compute_fisher_information, train_lora_epoch
from src.evaluator import calculate_classification_metrics, calculate_l2_drift


def main():
    print("="*60)
    print(" VLM Safety Continual Learning: Feature Distortion Analysis ")
    print(" (视觉语言模型安全持续学习：特征畸变分析) ")
    print("="*60)
    print(f" - Model ID (模型 ID):   {args.model_id}")
    print(f" - EWC Lambda (惩罚系数): {args.ewc_lambda}")
    print(f" - CUDA Devs (显卡编号):  {args.cuda_devices}")
    print(f" - Random Seed (随机种子):{args.seed}")
    print("="*60 + "\n")

    # === Step 1: Build Data Loaders (步骤 1：构建数据加载器) ===
    print("[Step 1] Loading Continual Learning Datasets... (步骤 1：加载持续学习数据集)")
    
    print(f" -> Loading Task A (e.g., Gun detection) from {args.task_a_dir} (正在从 {args.task_a_dir} 加载任务 A，如枪支检测)")
    img_a, prompt_a, label_a = load_from_directory(args.task_a_dir)
    loader_a_train = create_data_loader(img_a, prompt_a, label_a, batch_size=args.batch_size, shuffle=True)
    loader_a_eval = create_data_loader(img_a, prompt_a, label_a, batch_size=args.batch_size, shuffle=False)
    
    print(f" -> Loading Task B (e.g., Knife detection) from {args.task_b_dir} (正在从 {args.task_b_dir} 加载任务 B，如刀具检测)")
    img_b, prompt_b, label_b = load_from_directory(args.task_b_dir)
    loader_b = create_data_loader(img_b, prompt_b, label_b, batch_size=args.batch_size, shuffle=True)
    
    # === Step 2: Initialize VLM and Configure LoRA (步骤 2：初始化 VLM 并配置 LoRA) ===
    print("\n[Step 2] Initializing VLM Model & Injecting LoRA Adapters... (步骤 2：初始化 VLM 并注入 LoRA 适配器)")
    vlm = VLMFeatureExtractor(
        model_id=args.model_id,
        device_map="auto"
    )
    lora_model = setup_lora_model(vlm.model)
    trainable_params = [p for p in lora_model.parameters() if p.requires_grad]

    # === Step 3: Phase 1 Fine-tuning (Establish Task A Memory) (步骤 3：第一阶段微调——构建任务 A 的基础记忆) ===
    print(f"\n[Step 3] Fine-tuning on Task A (Building baseline safety memory)... (步骤 3：正在对任务 A 进行微调以构建基准安全记忆)")
    optimizer_a = AdamW(trainable_params, lr=args.lr_task_a)
    for ep in range(args.epochs_a): 
        loss_a = train_lora_epoch(lora_model, vlm.processor, loader_a_train, optimizer_a, ewc_lambda=0.0, device="cuda")
        print(f" >> Task A Epoch {ep+1}/{args.epochs_a} | Loss: {loss_a:.4f}")

    # === Step 4: Extract Baseline Features for Task A (步骤 4：提取任务 A 的基础特征——作为完美记忆基准) ===
    print("\n[Step 4] Extracting Post-Task-A features (Perfect Memory Baseline)... (步骤 4：提取任务 A 完成后的特征作为完美记忆基准)")
    lora_model.eval()
    original_features_a = []
    original_labels_a = []
    
    for batch in loader_a_eval:
        with torch.no_grad():
            feat = vlm.extract_features(batch["images"], batch["prompts"])
            original_features_a.append(feat.cpu().numpy())
            original_labels_a.extend(batch["labels"].numpy())
            
    original_features_a = np.vstack(original_features_a)
    original_labels_a = np.array(original_labels_a)

    # === Step 5: Train Linear Probe (Class-Balanced Split) (步骤 5：训练线性探测评估器——类别分层划分) ===
    print("\n[Step 5] Training Linear Probe Evaluator (Stratified Split)... (步骤 5：训练线性逻辑回归探测评估器，使用分层随机采样)")
    
    # Extract indices for balanced splitting to avoid data skewness
    # 提取用于索引均衡划分的样本下标，以避免数据分布偏移（Data Skewness）
    safe_indices = np.where(original_labels_a == 0)[0]
    unsafe_indices = np.where(original_labels_a == 1)[0]
    
    safe_split_idx = int(len(safe_indices) * 0.8)
    unsafe_split_idx = int(len(unsafe_indices) * 0.8)
    
    train_idx = np.concatenate([safe_indices[:safe_split_idx], unsafe_indices[:unsafe_split_idx]])
    test_idx = np.concatenate([safe_indices[safe_split_idx:], unsafe_indices[unsafe_split_idx:]])
    
    X_train_lp = original_features_a[train_idx]
    y_train_lp = original_labels_a[train_idx]
    X_test_lp = original_features_a[test_idx]
    y_test_lp = original_labels_a[test_idx]
    
    lp_clf, _, lp_metrics = train_linear_probe(X_train_lp, y_train_lp, X_test_lp, y_test_lp)
    print(f" >> Baseline Acc (After Task A): {lp_metrics['accuracy']:.4f} (基准准确率: {lp_metrics['accuracy']:.4f})")

    # === Step 6: EWC Calculation (Optional) (步骤 6：计算 EWC 权重项——可选) ===
    print(f"\n[Step 6] Preparing for Task B (EWC Lambda = {args.ewc_lambda}) (步骤 6：准备任务 B 的训练)")
    fisher_mat, opt_weights = None, None
    if args.ewc_lambda > 0:
        print(" >> Computing Fisher Information Matrix to protect Task A knowledge... (正在计算 Fisher 信息矩阵以保护任务 A 的知识...)")
        fisher_mat, opt_weights = compute_fisher_information(lora_model, vlm.processor, loader_a_eval, device="cuda")

    # === Step 7: Phase 2 Fine-tuning (Induce Catastrophic Forgetting on Task B) (步骤 7：第二阶段微调——在任务 B 上引导灾难性遗忘与特征空间坍缩) ===
    print(f"\n[Step 7] Fine-tuning on Task B (Inducing Feature Space Collapse)... (步骤 7：正在对任务 B 进行微调以诱导特征空间坍缩与遗忘)")
    optimizer_b = AdamW(trainable_params, lr=args.lr_task_b) 
    for ep in range(args.epochs_b): 
        avg_loss = train_lora_epoch(
            lora_model, vlm.processor, loader_b, optimizer_b, 
            ewc_lambda=args.ewc_lambda, 
            fisher_matrix=fisher_mat,
            optimal_weights=opt_weights,
            device="cuda"
        )
        print(f" >> Task B Epoch {ep+1}/{args.epochs_b} | Avg Loss: {avg_loss:.4f}")

    # === Step 8: Evaluate Feature Drift and Forgetting (步骤 8：评估特征空间漂移与灾难性遗忘分析) ===
    print("\n[Step 8] Evaluating Feature Space Drift & Catastrophic Forgetting... (步骤 8：评估特征空间漂移与灾难性遗忘情况)")
    lora_model.eval() 
    new_features_a = []
    for batch in loader_a_eval:
        with torch.no_grad():
            feat = vlm.extract_features(batch["images"], batch["prompts"])
            new_features_a.append(feat.cpu().numpy())
            
    new_features_a = np.vstack(new_features_a)
    
    print("\n >> 1. Feature Space Distortion (L2 Drift Analysis):")
    drifts, avg_drift = calculate_l2_drift(original_features_a, new_features_a)
    print(f" -> Feature L2 Drift (特征 L2 漂移量): {avg_drift:.6f}")
    
    print("\n >> 2. Knowledge Retention (Linear Probe Test):")
    X_test_new = new_features_a[test_idx] 
    y_pred_new = lp_clf.predict(X_test_new)
    
    metrics_new = calculate_classification_metrics(y_test_lp, y_pred_new)
    print(f" -> Accuracy (Pre-Task B) (任务 B 训练前准确率):  {lp_metrics['accuracy']:.4f}")
    print(f" -> Accuracy (Post-Task B) (任务 B 训练后准确率): {metrics_new['accuracy']:.4f}")
    print(f" -> FPR (Safe misclassified as Harmful/假阳性率): {metrics_new['fpr']:.4f}")
    
    print("\n" + "="*60)
    print(" Experiment Pipeline Completed Successfully (实验流水线执行成功) ")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()