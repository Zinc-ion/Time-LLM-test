# import os
# import torch
# from pate.PATE_metric import PATE
#
# def evaluate_and_store(test_score, truth_labels, file_key="result", model_name="model"):
#     # 确保标签类型正确
#     if truth_labels.dtype == torch.bfloat16:
#         truth_labels = truth_labels.to(torch.float32)
#     # 转换为numpy数组
#     truth_labels = truth_labels.cpu().numpy()
#     test_score = test_score.cpu().numpy() if isinstance(test_score, torch.Tensor) else test_score
#     # 计算PATE分数
#     pate = PATE(truth_labels, test_score, binary_scores=False)
#     print(f"PATE 分数: {round(pate, 4)}")
#     # 确保存储目录存在
#     if not os.path.exists(model_name):
#         os.makedirs(model_name, exist_ok=True)
#     # 保存结果
#     file_name = os.path.join(model_name, f"{model_name}_{file_key}.txt")
#     with open(file_name, 'w') as file:
#         file.write(f"PATE: {round(pate, 4)}\n")
#         file.write(f"结果标识: {file_key}\n")
#         file.write(f"测试样本数: {len(truth_labels)}\n")
#         file.write(f"异常样本数: {int(sum(truth_labels))}\n")
#
# def model_inferences_ad(test_set, truth_label, file_key, clf, model_name):
#     # 获取异常分数
#     scores = clf.decision_function(test_set)
#     # 评估并存储结果
#     evaluate_and_store(scores, truth_label, file_key=file_key, model_name=model_name)
#     print(f"{model_name}_{file_key} 处理完成!!")

import os
import torch
from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate_and_store(test_score, truth_labels, file_key="result", model_name="model", threshold=0.5):
    # 确保标签类型正确
    if truth_labels.dtype == torch.bfloat16:
        truth_labels = truth_labels.to(torch.float32)
    # 转换为numpy数组
    truth_labels = truth_labels.cpu().numpy().astype(int)
    test_score = test_score.cpu().numpy() if isinstance(test_score, torch.Tensor) else test_score

    y_pred = (test_score >= threshold).astype(int)

    precision = precision_score(truth_labels, y_pred)
    recall = recall_score(truth_labels, y_pred)
    f1 = f1_score(truth_labels, y_pred)

    print(f"Precision: {round(precision, 4)}, Recall: {round(recall, 4)}, F1: {round(f1, 4)}")

    if not os.path.exists(model_name):
        os.makedirs(model_name, exist_ok=True)
    # 保存结果
    file_name = os.path.join(model_name, f"{model_name}_{file_key}.txt")
    with open(file_name, 'w') as file:
        file.write(f"Precision: {round(precision, 4)}\n")
        file.write(f"Recall: {round(recall, 4)}\n")
        file.write(f"F1: {round(f1, 4)}\n")
        file.write(f"结果标识: {file_key}\n")
        file.write(f"测试样本数: {len(truth_labels)}\n")
        file.write(f"异常样本数: {int(sum(truth_labels))}\n")

def model_inferences_ad(test_set, truth_label, file_key, clf, model_name, threshold=0.5):
    # 获取异常分数
    scores = clf.decision_function(test_set)
    # 评估并存储结果（传入阈值参数）
    evaluate_and_store(scores, truth_label, file_key=file_key, model_name=model_name, threshold=threshold)
    print(f"{model_name}_{file_key} 处理完成!!")