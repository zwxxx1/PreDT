import math
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, matthews_corrcoef, accuracy_score
from scipy.stats import pearsonr, spearmanr

def print_metrics(name, metrics):
    """统一打印指标"""
    print(
        f"{name} -> "
        f"Pearson: {metrics['pearson']:.4f}, "
        f"Spearman: {metrics['spearman']:.4f}, "
        f"RMSE: {metrics['rmse']:.4f}, "
        f"MAE: {metrics['mae']:.4f}, "
        f"MCC: {metrics['mcc']:.4f}, "
        f"Acc: {metrics['accuracy']:.4f}",
        f"precision: {metrics['precision']:.4f}"
    )


def compute_metrics(y_true, y_pred):
    import numpy as np
    import math
    from sklearn.metrics import (
        mean_squared_error, mean_absolute_error,
        matthews_corrcoef, accuracy_score, precision_score,
        recall_score, f1_score
    )
    from scipy.stats import pearsonr, spearmanr

    # ---------- 回归指标（保持不变） ----------
    pearson_corr, _ = pearsonr(y_true, y_pred)
    spearman_corr, _ = spearmanr(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    # ---------- 三分类转换逻辑 ----------
    def to_3class(x):
        if x > 2:
            return 2  # 大于2的类别
        elif x < -2:
            return 0  # 小于-2的类别
        else:
            return 1  # 中间区间（-2 ≤ x ≤ 2）

    # 转换真实值和预测值为三分类标签
    y_true_cls = np.array([to_3class(x) for x in y_true])
    y_pred_cls = np.array([to_3class(x) for x in y_pred])

    # ---------- 三分类指标 ----------
    # 马修斯相关系数（多分类适用）
    mcc = matthews_corrcoef(y_true_cls, y_pred_cls)
    # 准确率
    acc = accuracy_score(y_true_cls, y_pred_cls)
    # 精确率（macro：对每个类别单独计算再取平均，忽略样本不平衡）
    precision = precision_score(y_true_cls, y_pred_cls, average='macro', zero_division=0)
    # 召回率（macro平均）
    recall = recall_score(y_true_cls, y_pred_cls, average='macro', zero_division=0)
    # F1分数（macro平均）
    f1 = f1_score(y_true_cls, y_pred_cls, average='macro', zero_division=0)

    return {
        # 回归指标
        "pearson": pearson_corr,
        "spearman": spearman_corr,
        "rmse": rmse,
        "mae": mae,
        # 三分类指标
        "mcc": mcc,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }