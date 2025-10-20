import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from Util import setseed
from anomaly_util import AnomalyUtil


def generate_data_for_ad(node_id, data_type=torch.float32):
    setseed(42)
    # 构建文件路径
    base_dir = "/data/data/work/attack_injection/files/data/"
    train_path = f"{base_dir}/train/csv/{node_id}.csv"
    test_path = f"{base_dir}/eval/csv/{node_id}.csv"
    # 读取CSV文件
    with open(train_path, "r") as r:
        train_logs = [AnomalyUtil.row_data_to_log(row) for row in r]
    with open(test_path, "r") as r:
        test_logs = [AnomalyUtil.row_data_to_log(row) for row in r]
    # 提取标签
    train_labels = AnomalyUtil.extract_field_values(train_logs, "label")
    test_labels = AnomalyUtil.extract_field_values(test_logs, "label")
    # 提取特征
    fields = AnomalyUtil.get_field_names(train_logs[0])
    train_features = np.array([
        [AnomalyUtil.extract_field_value(log, field) for field in fields]
        for log in train_logs
    ])
    test_features = np.array([
        [AnomalyUtil.extract_field_value(log, field) for field in fields]
        for log in test_logs
    ])
    # 标准化
    scaler = StandardScaler()
    scaler.fit(train_features)
    train_norm = scaler.transform(train_features)
    test_norm = scaler.transform(test_features)
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(train_norm, train_labels, test_size=0.2, random_state=42,
                                                      stratify=train_labels)
    # 转换为torch张量
    X_train = torch.tensor(X_train, dtype=data_type)
    X_val = torch.tensor(X_val, dtype=data_type)
    X_test = torch.tensor(test_norm, dtype=data_type)
    y_train = torch.tensor(y_train, dtype=data_type)

    y_val = torch.tensor(y_val, dtype=data_type)
    y_test = torch.tensor(test_labels, dtype=data_type)

    return X_train, X_val, y_train, y_val, X_test, y_test
