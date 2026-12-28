# IMDB 情感分析实验结果摘要

## 1. 实验设置

- 数据集：IMDB 电影评论二分类（0 = Negative，1 = Positive）
- 数据来源：`D:\dataset\imdb` 本地 parquet（`manual_parquet`）
- 随机种子：42（random / numpy / torch / CUDA 全部固定，`cudnn.deterministic=True`）
- 数据划分：原始 train 按标签分层 8:2 划分为 train/val（20,000 / 5,000）；原始 test（25,000）仅用于最终评估
- 预处理：HTML 反转义、去 `<br>`、小写、去标点/特殊字符、分词、去停用词、Porter 词干提取；停用词因网络限制使用内置词表回退
- 防数据泄漏：TF-IDF 与词表仅在 train 上拟合；val/test 仅 transform/编码；test 不参与调参、早停与模型选择
- 运行环境：Python 3.12.13、PyTorch 2.5.1、CUDA 可用（NVIDIA GeForce RTX 4060 Laptop GPU）

## 2. 最佳模型

- 测试集 Macro-F1 最高模型：**TF-IDF + LogisticRegression（C=10.0）**
- 测试集 Accuracy = 0.8870，Macro-F1 = 0.8870，AUC = 0.9562
- 混淆矩阵（test）：TN=11104，FP=1396，FN=1429，TP=11071

## 3. 验证集与测试集指标汇总

| model | val_accuracy | val_macro_f1 | val_auc | test_accuracy | test_macro_f1 | test_auc | num_params | train_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF+LR | 0.8946 | 0.8946 | 0.9584 | 0.8870 | 0.8870 | 0.9562 | 50001 | 0.75 |
| TextCNN | 0.8698 | 0.8698 | 0.9402 | 0.8627 | 0.8627 | 0.9390 | 5928902 | 28.69 |
| GRU | 0.8596 | 0.8596 | 0.9290 | 0.8521 | 0.8520 | 0.9251 | 3739650 | 64.80 |

## 4. 验证集调参记录

| model | config | lr | dropout | embed_dim | val_accuracy | val_macro_f1 | val_auc | best_epoch | train_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF+LR | C=0.1 |  |  |  | 0.8622 | 0.8621 | 0.9362 |  | 0.4572 |
| TF-IDF+LR | C=1.0 |  |  |  | 0.8834 | 0.8834 | 0.9544 |  | 0.3207 |
| TF-IDF+LR | C=10.0 |  |  |  | 0.8946 | 0.8946 | 0.9584 |  | 0.7458 |
| TextCNN | textcnn_default | 0.001 | 0.5 | 128.0 | 0.8696 | 0.8695 | 0.9381 | 8.0 | 19.77 |
| TextCNN | textcnn_tuned | 0.0005 | 0.4 | 200.0 | 0.8698 | 0.8698 | 0.9402 | 8.0 | 28.69 |
| GRU | gru_default | 0.001 | 0.5 | 128.0 | 0.8596 | 0.8596 | 0.9290 | 5.0 | 64.80 |
| GRU | gru_tuned | 0.0005 | 0.3 | 100.0 | 0.8366 | 0.8360 | 0.9150 | 4.0 | 54.95 |

## 5. 混淆矩阵汇总（test）

| model | TN | FP | FN | TP | 负类错误率 | 正类错误率 | 总错误数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF+LR | 11104 | 1396 | 1429 | 11071 | 0.1143 | 0.1117 | 2825 |
| TextCNN | 10930 | 1570 | 1863 | 10637 | 0.1490 | 0.1256 | 3433 |
| GRU | 10860 | 1640 | 2058 | 10442 | 0.1646 | 0.1312 | 3698 |

## 6. 主要产物

- 模型：`results/models/`（`tfidf_vectorizer.joblib`、`lr_best.joblib`、`textcnn_best.pt`、`gru_best.pt`、`vocab.json`、`best_configs.json`）
- 日志：`results/logs/`（`environment.json`、`data_overview.json/md`、`tuning_log.csv`、`train_*.csv`、`eval_metrics.csv`、`confusion_matrices.csv`、`misclassified_samples.csv`、`classification_report_*.txt`）
- 图表：`results/figures/`（`confusion_lr.png`、`confusion_textcnn.png`、`confusion_gru.png`、`roc_lr.png`、`roc_textcnn.png`、`roc_gru.png`）

## 7. 结论

- TF-IDF + LR 是强基线，训练成本最低（0.75s），测试集 Macro-F1 最高（0.8870）；说明在 20,000 条训练样本规模下，word n-gram 稀疏特征已能有效捕捉情感词与短语。
- TextCNN 测试 Macro-F1 = 0.8627，优于 GRU（0.8520），训练时间约为 GRU 的一半；卷积核并行提取局部 n-gram 特征，适合本任务。
- GRU 采用 `pack_padded_sequence` 按真实序列长度取最后有效时间步，测试 Macro-F1 = 0.8520、AUC = 0.9251；训练日志显示其更快过拟合，早停分别在 epoch 7 / epoch 6 触发。
- 三个模型验证集与测试集指标差距均在 0.7~0.8 个百分点，测试集未见异常退化。
- 典型误分类主要来自标签噪声/评分与正文情感不一致、反语讽刺、混合情感与长评论主题漂移，以及否定/程度信息在分词和词干化中的损失。
