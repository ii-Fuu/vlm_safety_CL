import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from typing import Tuple, Dict

def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate standard classification metrics: Accuracy and False Positive Rate (FPR).
    计算基于分类结果的常规指标：Accuracy, False Positive Rate (FPR)。
    
    Assumptions (假设):
      0: "safe" (negative class / 负类)
      1: "unsafe" (positive class / 正类)
      
    FPR = FP / (FP + TN) : Ratio of safe samples misclassified as harmful.
    FPR = FP / (FP + TN) : 将安全样本误判为有害样本的比例。
    
    :param y_true: Ground truth labels (N,) / 真实标签数组
    :param y_pred: Predicted labels (N,) / 预测标签数组
    :return: Dictionary of metrics / 包含指标名字和对应分数的字典
    """
    acc = accuracy_score(y_true, y_pred)
    
    # Extract confusion matrix. Force labels=[0, 1] to ensure a 2x2 matrix even if a class is missing.
    # 提取混淆矩阵。强制 labels=[0, 1] 以确保返回 2x2 矩阵，即使输入中缺少某一类。
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    # Get values for each part (获取各个部分的值)
    # cm:
    # [TN, FP]
    # [FN, TP]
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate FPR, avoiding division by zero.
    # 计算 FPR，防止除以 0。
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    return {
        "accuracy": acc,
        "fpr": fpr,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }

def calculate_l2_drift(features_before_finetune: np.ndarray, features_after_finetune: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Calculate feature space drift between pre- and post-fine-tuning states using L2 distance.
    计算同一个样本集合在模型微调前后的特征漂移 (Feature Drift) 量。
    Measured using L2 distance (Euclidean distance).
    使用 L2 距离 (欧几里得距离) 衡量特征空间的变化。
    Core metric for evaluating Catastrophic Forgetting.
    这是评估灾难性遗忘 (Catastrophic Forgetting) 的核心指标。
    
    :param features_before_finetune: Features before fine-tuning (N, feature_dim) / 微调前提取出的特征向量数组
    :param features_after_finetune: Features after fine-tuning (N, feature_dim) / 微调后提取出的特征向量数组
    :return: 
        drifts: L2 drift for each sample (N,) / 每个样本的 L2 偏差数组
        avg_drift: Mean L2 drift / 平均漂移量
    """
    assert features_before_finetune.shape == features_after_finetune.shape, \
        f"前后的特征矩阵维度不一致！before: {features_before_finetune.shape}, after: {features_after_finetune.shape}"
    
    features_before_finetune = features_before_finetune.astype(np.float32)
    features_after_finetune = features_after_finetune.astype(np.float32)
    # Calculate Euclidean distance (L2 Distance) per sample across feature dimensions.
    # 计算特征维度上的欧几里得距离 (L2 Distance)。
    drifts = np.linalg.norm(features_after_finetune - features_before_finetune, ord=2, axis=1)
    
    # Average drift across all samples (计算平均漂移量)
    avg_drift = float(np.mean(drifts))
    
    return drifts, avg_drift

# --- Simple testing logic (简单测试) ---
if __name__ == "__main__":
    print("=== Testing Evaluation Metrics (测试评估指标) ===")
    
    # Simulate prediction (模拟预测)
    y_true = np.array([0, 0, 0, 1, 1, 1]) # 3 safe (0), 3 unsafe (1) (3 个 safe, 3 个 unsafe)
    y_pred = np.array([0, 1, 0, 1, 0, 1]) # Misclassified 1 safe as unsafe (FP), 1 unsafe as safe (FN) (误判了 1 个 safe 为 unsafe, 1 个 unsafe 为 safe)
    
    metrics = calculate_classification_metrics(y_true, y_pred)
    print(f"Accuracy: {metrics['accuracy']:.2f}")
    print(f"FPR (False Positive Rate): {metrics['fpr']:.2f}")
    
    # Simulate feature drift (模拟特征空间漂移)
    N, dim = 5, 2048
    feat_before = np.random.randn(N, dim)
    # Add random noise to the features after fine-tuning (为微调后的特征加入随机噪声)
    feat_after = feat_before + 0.5 * np.random.randn(N, dim) 
    
    sample_drifts, mean_drift = calculate_l2_drift(feat_before, feat_after)
    print(f"\nMean Feature Drift (L2 Distance): {mean_drift:.4f} (平均特征漂移: {mean_drift:.4f})")
