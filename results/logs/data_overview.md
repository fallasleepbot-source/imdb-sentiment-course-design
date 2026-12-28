# IMDB 数据概览

- 数据集：IMDB Movie Reviews 二分类情感分析（0 = Negative，1 = Positive）
- 数据来源：`manual_parquet`（`D:\dataset\imdb\train-00000-of-00001.parquet` 与 `test-00000-of-00001.parquet`，由 Stanford `aclImdb_v1` 转换得到，列名为 `text`、`label`）
- 原始规模：原始 train 25,000 条，原始 test 25,000 条，共 50,000 条
- 随机种子：42
- 划分方式：原始 train 按 label 分层 8:2 划分为 train/val；原始 test 完整保留为最终 test
- 停用词来源：`fallback_builtin`（本地网络代理限制，NLTK stopwords 下载失败，使用内置英文停用词表回退）
- 空文本过滤：train / val / test 均去除 0 条

## 各划分样本量与类别分布

| 划分 | 样本数 | 负类(0) | 正类(1) | 正类比例 |
| --- | --- | --- | --- | --- |
| train | 20000 | 10000 | 10000 | 0.5000 |
| val | 5000 | 2500 | 2500 | 0.5000 |
| test | 25000 | 12500 | 12500 | 0.5000 |

## 清洗后文本长度统计（词数）

| 划分 | 平均长度 | 中位数 | P95 | 最大长度 | 超过 max_len(256) 比例 |
| --- | --- | --- | --- | --- | --- |
| train | 120.59 | 89.0 | 312.0 | 926 | 0.0843 |
| val | 120.82 | 90.0 | 310.0 | 1410 | 0.0832 |
| test | 117.84 | 88.0 | 304.0 | 1157 | 0.0786 |

## 预处理说明

- `html.unescape` 反转义 HTML 实体
- 去除 `<br />` 标签
- 转小写
- 移除非字母字符（按空白切分单词）
- 按空白分词
- 去除停用词（NLTK stopwords 不可用时使用内置英文停用词表回退）
- `PorterStemmer` 词干提取
- 去除清洗后空文本
- 所有拟合步骤（TF-IDF、词表）只使用 train

## 防数据泄漏说明

- 先完成 train/val/test 分层划分，再进行文本清洗。
- TF-IDF 向量化器仅在 train 上 `fit_transform`；val/test 只做 `transform`。
- 深度模型词表仅由 train 文本构建（`min_freq=2`，`PAD=0`，`UNK=1`）；val/test 只做 id 编码。
- test 只在 Cell 7 的最终评估阶段使用一次，不用于调参、早停或模型选择。
