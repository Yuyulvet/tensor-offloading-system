"""
逐步测试 V6 能跑的最大 batch size
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch, torch.nn as nn

def make_batch(bs, device='cpu'):
    inp = torch.randint(0, 10000, (bs, 128))
    lbl = torch.randint(0, 2, (bs,))
    return inp.to(device), lbl.to(device)

def test_v6_bs(bs):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    from baseline_system.models.transformer import TransformerClassifier

    model = TransformerClassifier(
        vocab_size=10000, d_model=768, nhead=12,
        num_layers=12, num_classes=2, max_len=128, dropout=0.1
    )

    class Wrapper(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.add_module('embedding', base.embedding)
            self.add_module('pos_encoder', base.pos_encoder)
            self.add_module('transformer_encoder', base.transformer_encoder)
            self.add_module('dropout', base.dropout)
            self.add_module('fc', base.fc)
            self.d_model = base.d_model
            self.embed_tokens = base.embedding
            self.embed = base.embedding
            self.wte = base.embedding
            self.layers = base.transformer_encoder.layers
            self.transformer_layers = base.transformer_encoder.layers
            self.transformer_blocks = base.transformer_encoder.layers
            self.h = base.transformer_encoder.layers
            self.norm = None
            self.layer_norm = None
            self.lm_head = base.fc
            self.head = base.fc
            self.classifier = base.fc
        def forward(self, x):
            import math
            x = self.embedding(x) * math.sqrt(self.d_model)
            pos_enc = getattr(self, 'pos_encoder', None)
            if pos_enc is not None:
                x = pos_enc(x)
            x = self.dropout(x)
            x = x.transpose(0, 1)
            x = self.transformer_encoder(x)
            x = x.transpose(0, 1)
            x = x.mean(dim=1)
            x = self.dropout(x)
            x = self.fc(x)
            return x

    wrapped = Wrapper(model)
    opt = torch.optim.Adam(wrapped.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()

    from adaptive_offloading_system.training import create_adaptive_act_offload_trainer
    trainer = create_adaptive_act_offload_trainer(
        model=wrapped, optimizer=opt, criterion=crit,
        memory_limit_gb=0.001,  # 强制全部层 offload
        profile_steps=0,
        verbose=True,
    )

    wrapped.train()
    peak_mb = 0.0
    status = 'success'

    try:
        for step in range(3):
            inp, lbl = make_batch(bs, 'cpu')
            torch.cuda.reset_peak_memory_stats()
            trainer.train_step(inp, lbl)
            peak = torch.cuda.max_memory_allocated() / 1024**2
            peak_mb = max(peak_mb, peak)
            print(f"    step {step}: peak={peak:.0f}MB")
    except RuntimeError as e:
        status = 'OOM' if 'out of memory' in str(e).lower() else f'error: {e}'
    except Exception as e:
        import traceback
        status = f'error: {e}'
        traceback.print_exc()

    del trainer, wrapped, model, opt, crit
    torch.cuda.empty_cache()
    return status, peak_mb

if __name__ == '__main__':
    print(f"GPU: {torch.cuda.get_device_properties(0).name}")
    bs = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    print(f"\nTesting V6 at batch={bs} (mem_limit=0.001GB)\n")
    status, peak = test_v6_bs(bs)
    print(f"\nResult: status={status}, peak={peak:.0f}MB")
