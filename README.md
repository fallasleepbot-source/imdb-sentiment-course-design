# IMDB 情感分析课程设计（PyTorch：TF-IDF+LR / TextCNN / GRU）

## 项目简介

基于 IMDB 电影评论数据集完成二分类情感分析，仅使用 PyTorch，不使用 TensorFlow/Keras。项目包含：

- 数据清洗与预处理：HTML 反转义、去 `<br>`、小写、去标点/特殊字符、分词、去停用词、Porter 词干提取；
- 数据划分：原始 train 按标签分层 8:2 划分为 train/val，原始 test 保留为最终 test；
- 基线模型：TF-IDF + LogisticRegression（验证集手动调 C）；
- 深度模型：TextCNN、GRU（验证集小规模调参、Dropout、weight_decay、ReduceLROnPlateau、EarlyStopping）；
- 评估指标：Accuracy、Macro-F1、混淆矩阵、ROC/AUC、classification_report；
- 误差分析与模型对比，以及详细的课程设计报告 `report.md`。

## 实验结果概览

| 模型 | Val Acc | Val Macro-F1 | Val AUC | Test Acc | Test Macro-F1 | Test AUC | 参数量 | 训练耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF+LR | 0.8946 | 0.8946 | 0.9584 | 0.8870 | 0.8870 | 0.9562 | 50,001 | 0.75s |
| TextCNN | 0.8698 | 0.8698 | 0.9402 | 0.8627 | 0.8627 | 0.9390 | 5,928,902 | 28.69s |
| GRU | 0.8596 | 0.8596 | 0.9290 | 0.8521 | 0.8520 | 0.9251 | 3,739,650 | 64.80s |

最佳测试模型为 **TF-IDF + LR**（Test Macro-F1 = 0.8870，Test AUC = 0.9562）。

## 目录结构

```text
项目根目录（Notebook 所在目录）/
├─ Untitled.ipynb
├─ README.md
├─ requirements.txt
├─ report.md
├─ AI_USE.md
├─ data/
│  ├─ 下载说明.md
│  └─ splits/                 # 划分索引、清洗后 CSV、编码序列 npy
└─ results/
   ├─ summary.md
   ├─ logs/                   # environment.json、data_overview.json/md、tuning_log.csv、train_*.csv、eval_metrics.csv、confusion_matrices.csv、misclassified_samples.csv 等
   ├─ figures/                # confusion_*.png、roc_*.png
   └─ models/                 # tfidf_vectorizer.joblib、lr_best.joblib、textcnn_best.pt、gru_best.pt、vocab.json、best_configs.json 等
```

## 环境要求

- Python 3.9+，PyTorch >= 2.0，其余依赖见 `requirements.txt`；
- Windows 兼容：DataLoader 的 `num_workers=0`；
- 实验实际环境记录见 `results/logs/environment.json`：Python 3.12.13、PyTorch 2.5.1、NVIDIA GeForce RTX 4060 Laptop GPU、CUDA 可用。

## 运行顺序

1. 在项目根目录启动 Jupyter Notebook（Kernel 选择已安装 PyTorch 的环境）；
2. 打开 `Untitled.ipynb`，按 Cell 1 → Cell 8 顺序运行；
3. Cell 1~7 完成数据准备、模型训练、调参与最终评估，并写出日志、模型、指标与图表；
4. Cell 8 只读取已有日志与指标文件并输出摘要与文件树，不再生成或改写任何 `.md` 文本文件；
5. `README.md`、`report.md`、`results/summary.md`、`results/logs/data_overview.md` 等文档已根据实际实验数据直接生成在项目目录中。

## 随机种子与可复现性

- 固定随机种子 `SEED = 42`，设置 `random`、`numpy`、`torch`、CUDA 随机种子，`cudnn.deterministic=True`；
- DataLoader 的 `generator` 在每次训练前重置为 seed 42；
- train/val 划分固定 `random_state=42` 且按标签分层；
- TF-IDF 只在 train 上 fit；词表只由 train 构建；val/test 只 transform/编码；
- test 只在 Cell 7 进行最终评估，不参与调参、早停或模型选择。

## 数据路径

- `D:\dataset\imdb`：IMDB 本地 parquet（`train-00000-of-00001.parquet`、`test-00000-of-00001.parquet`），另有 `aclImdb` 原始目录备用；
- `D:\dataset\hf`：HuggingFace 缓存目录；
- `D:\dataset\nltk_data`：NLTK 数据目录；
- 详细说明见 `data/下载说明.md`。

## 预期输出

- `results/logs/environment.json`
- `results/logs/data_overview.json`、`results/logs/data_overview.md`
- `results/logs/tuning_log.csv`、`results/logs/train_textcnn_*.csv`、`results/logs/train_gru_*.csv`
- `results/logs/eval_metrics.csv`、`results/logs/confusion_matrices.csv`、`results/logs/model_comparison.csv`
- `results/logs/misclassified_samples.csv`、`results/logs/classification_report_*.txt`
- `results/figures/confusion_lr.png`、`confusion_textcnn.png`、`confusion_gru.png`
- `results/figures/roc_lr.png`、`roc_textcnn.png`、`roc_gru.png`
- `results/models/tfidf_vectorizer.joblib`、`lr_best.joblib`、`vocab.json`、`textcnn_best.pt`、`gru_best.pt`、`best_configs.json`
- `results/summary.md`、`README.md`、`requirements.txt`、`AI_USE.md`、`data/下载说明.md`、`report.md`

## 复现步骤

```bash
pip install -r requirements.txt
jupyter notebook
```

打开 `Untitled.ipynb`，Restart & Run All。若无 GPU，GRU 训练较慢，可等待早停；有 CUDA 时自动使用 GPU。完整分析见 `report.md`。
