"""
数据集加载和预处理
支持 IMDB 情感分类数据集 + Dummy 随机数据
"""
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter


class IMDBDataset(Dataset):
    """IMDB 数据集包装器"""
    def __init__(self, data, vocab, tokenizer, max_len=512):
        self.data = list(data)
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        label, text = self.data[idx]

        # 分词
        tokens = self.tokenizer(text)

        # 转换为索引
        indices = [self.vocab.get(token, self.vocab.get("<unk>", 0)) for token in tokens]

        # 截断或填充
        if len(indices) > self.max_len:
            indices = indices[:self.max_len]
        else:
            pad_idx = self.vocab.get("<pad>", 0)
            indices = indices + [pad_idx] * (self.max_len - len(indices))

        # 标签：neg=0, pos=1
        label_idx = 1 if label == "pos" else 0

        return torch.tensor(indices, dtype=torch.long), torch.tensor(label_idx, dtype=torch.long)


def yield_tokens(data_iter, tokenizer):
    """生成 token 迭代器"""
    for _, text in data_iter:
        yield tokenizer(text)


def _build_vocab(train_iter, tokenizer, vocab_size=10000):
    """
    从训练集构建词表
    返回: vocab(dict-like), 其中包含 <unk>, <pad>
    """
    counter = Counter()
    for tokens in yield_tokens(train_iter, tokenizer):
        counter.update(tokens)

    # 预留两个特殊符号
    most_common = counter.most_common(max(0, vocab_size - 2))
    stoi = {"<unk>": 0, "<pad>": 1}
    idx = len(stoi)
    for token, _ in most_common:
        if token not in stoi:
            stoi[token] = idx
            idx += 1

    # 提供一个简单的 dict 接口
    class Vocab(dict):
        def __missing__(self, key):
            return self["<unk>"]

    vocab = Vocab(stoi)
    return vocab


def create_imdb_dataloaders(
    batch_size=32,
    max_len=512,
    vocab_size=10000,
    num_workers=0,
):
    """
    创建 IMDB 数据加载器

    优先使用 torchtext，如果不可用则自动退回 Dummy 数据。

    返回:
        train_loader, test_loader, vocab
    """
    try:
        from torchtext.datasets import IMDB
        from torchtext.data.utils import get_tokenizer

        print("Loading IMDB dataset with torchtext...")

        tokenizer = get_tokenizer("basic_english")

        # 由于 IMDB(train) 是可迭代的，我们先复制一份列表用于构建 vocab，避免多次遍历迭代器出问题
        train_iter = list(IMDB(split="train"))
        test_iter = list(IMDB(split="test"))

        # 构建词表
        vocab = _build_vocab(train_iter, tokenizer, vocab_size=vocab_size)

        # 构建 Dataset
        train_dataset = IMDBDataset(train_iter, vocab, tokenizer, max_len=max_len)
        test_dataset = IMDBDataset(test_iter, vocab, tokenizer, max_len=max_len)

        # DataLoader
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        return train_loader, test_loader, vocab

    except Exception as e:
        # 安全兜底：没装 torchtext 或下载失败时，退回 Dummy 数据
        print(f"Warning: failed to load IMDB dataset ({e}), falling back to dummy data.")
        return create_dummy_dataloaders(batch_size, num_samples=1000, seq_len=max_len)


# 简化版：使用随机数据（用于快速测试）
class DummyDataset(Dataset):
    """虚拟数据集，用于快速测试"""
    def __init__(self, num_samples=1000, seq_len=512, vocab_size=10000):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        x = torch.randint(0, self.vocab_size, (self.seq_len,))
        y = torch.randint(0, 2, (1,)).item()
        return x, y


def create_dummy_dataloaders(batch_size=32, num_samples=1000, seq_len=512):
    """创建虚拟数据加载器（用于快速测试）"""
    train_dataset = DummyDataset(num_samples, seq_len)
    test_dataset = DummyDataset(num_samples // 5, seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, None
