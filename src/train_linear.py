import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from typing import Tuple, Dict

def train_linear_probe(
    X_train: np.ndarray, 
    y_train: np.ndarray, 
    X_test: np.ndarray, 
    y_test: np.ndarray,
    random_state: int = 42
) -> Tuple[LogisticRegression, np.ndarray, Dict[str, float]]:
    """
    Train a Linear Probe classifier using extracted high-dimensional features.
    使用提取的高维特征训练一个线性探针 (Linear Probe) 分类器。
    
    :param X_train: Training features (N_train, feature_dim) / 训练集特征矩阵
    :param y_train: Training labels (N_train,) / 训练集标签数组
    :param X_test: Testing features (N_test, feature_dim) / 测试集特征矩阵
    :param y_test: Testing labels (N_test,) / 测试集标签数组
    :param random_state: Random seed for reproducibility / 随机种子
    :return: 
        clf: Trained LogisticRegression model / 训练好的 LogisticRegression 模型
        y_pred_proba: Prediction probabilities for positive class / 测试集上正类的预测概率
        metrics: Dictionary of evaluation metrics / 包含评估指标的字典
    """
    print(f"Starting Linear Probe baseline training... (开始训练 Linear Probe 基线模型...)")
    print(f" - Training feature dimensions (训练集特征维度): {X_train.shape}")
    print(f" - Testing feature dimensions (测试集特征维度): {X_test.shape}")
    
    # Instantiate the linear logistic regression classifier.
    # 实例化线性逻辑回归分类器。
    # Increase max_iter to ensure convergence on high-dimensional features.
    # 增加 max_iter 以确保使用梯度下降时能够在高维特征上收敛。
    clf = LogisticRegression(
        random_state=random_state, 
        max_iter=1000,
        class_weight='balanced' # Address potential data imbalance (考虑数据不平衡问题)
    )
    
    # Train the classifier on frozen features (在提取出的恒定特征上训练分类器)
    clf.fit(X_train, y_train)
    
    # Evaluate the model (评估模型)
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1] # Probability of positive class (正类概率)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Linear Probe training completed! Test Accuracy: {acc:.4f} (Linear Probe 训练完成！测试集 Accuracy: {acc:.4f})")
    
    metrics = {
        "accuracy": acc
    }
    
    return clf, y_pred_proba, metrics

# --- Local rapid testing code (本地快速测试代码) ---
if __name__ == "__main__":
    # Simulate high-dimensional vectors extracted from LLaVA using a random feature matrix.
    # 使用随机特征矩阵模拟从 LLaVA 提取的高维向量。
    # LLaVA-1.5-7b feature dimension is 4096 (LLaVA-1.5-7b 特征维度为 4096)。
    print("=== Testing Linear Probe (测试 Linear Probe) ===")
    feature_dim = 4096 
    N_train, N_test = 100, 20
    
    dummy_X_train = np.random.randn(N_train, feature_dim)
    dummy_y_train = np.random.randint(0, 2, N_train)
    
    dummy_X_test = np.random.randn(N_test, feature_dim)
    dummy_y_test = np.random.randint(0, 2, N_test)
    
    model, probs, result_metrics = train_linear_probe(
        dummy_X_train, dummy_y_train, dummy_X_test, dummy_y_test
    )
