# IMDB 数据下载与 D:\dataset 放置说明

## 1. 目录约定
所有下载数据统一放在 D:\dataset：

~~~text
D:\dataset\
├─ hf\            HuggingFace 数据集缓存目录
├─ nltk_data\     NLTK 数据目录（stopwords）
└─ imdb\          IMDB 本地数据目录（parquet 或解压后的 aclImdb）
   ├─ train-00000-of-00001.parquet
   ├─ test-00000-of-00001.parquet
   └─ aclImdb\   （可选：原始目录结构）
~~~

## 2. 当前推荐：本地 parquet（离线可用）
Notebook 的 Cell 2 会优先读取 D:\dataset\imdb 下的 train*.parquet 与 test*.parquet。
这些文件可由 aclImdb 原始数据转换得到，列名为 text 与 label。
读取时不会访问网络，适合离线环境。

## 3. 其他方式一：HuggingFace 镜像联网
若网络无法直接访问 huggingface.co，可在 Cell 1 最顶部（import datasets 之前）加入：

~~~python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
~~~

重启 Kernel 后再运行 Cell 1 与 Cell 2。也可从镜像页手动下载 parquet 文件：
https://hf-mirror.com/datasets/stanfordnlp/imdb/tree/main/plain_text
下载 train-00000-of-00001.parquet 与 test-00000-of-00001.parquet 放入 D:\dataset\imdb。

## 4. 其他方式二：Stanford 原始压缩包
可下载 https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
并解压到 D:\dataset\imdb，使目录结构为 D:\dataset\imdb\aclImdb\train 与 aclImdb\test。
Cell 2 同样支持读取该目录结构。

## 5. NLTK 停用词
Cell 2 会尝试下载 stopwords 到 D:\dataset\nltk_data。若网络受限（例如代理或 DNS 无法访问 raw.githubusercontent.com），
代码会打印警告并使用内置英文停用词表回退，不会中断运行；data_overview.json 中会记录 stopword_source。

## 6. 说明
- 程序不会伪造数据，也不会在下载失败时静默跳过；若所有方式都失败，Cell 2 会抛出明确错误并提示上述步骤。
- 原始 train 在 Notebook 中按标签分层 8:2 划分 train/val；原始 test 保留为最终 test。
- 清洗后的划分文件与序列保存到项目目录 data/splits/，可通过固定随机种子 42 完整重建。
