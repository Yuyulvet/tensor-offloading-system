import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerClassifier(nn.Module):
    """Transformer分类器"""
    def __init__(self, vocab_size=10000, d_model=256, nhead=8, num_layers=6, 
                 num_classes=2, max_len=512, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Embedding层
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        # Transformer Encoder层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # 分类头
        self.fc = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, return_intermediates=False):
        """
        前向传播
        x: [batch_size, seq_len]
        return_intermediates: 是否返回中间激活值（用于offloading分析）
        """
        intermediates = {}
        
        # Embedding + 位置编码
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        if return_intermediates:
            intermediates['embedding'] = x
        
        # Transformer编码
        x = self.transformer_encoder(x)
        
        if return_intermediates:
            intermediates['encoder_output'] = x
        
        # 取[CLS] token（第一个token）或平均池化
        x = x.mean(dim=1)  # [batch_size, d_model]
        
        if return_intermediates:
            intermediates['pooled'] = x
        
        # 分类
        x = self.dropout(x)
        x = self.fc(x)
        
        if return_intermediates:
            return x, intermediates
        return x


def create_transformer(num_layers=6, d_model=256, vocab_size=10000, num_classes=2):
    """创建Transformer模型的工厂函数"""
    return TransformerClassifier(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=8,
        num_layers=num_layers,
        num_classes=num_classes,
        max_len=512,
        dropout=0.1
    )
