"""Test: saved_tensors_hooks compatibility with TransformerClassifier."""
import sys, math, torch, torch.nn as nn
sys.path.insert(0, 'D:/year3/project/adaptive_offloading_project1/adaptive_offloading_project')

from baseline_system.models.transformer import TransformerClassifier

class Wrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.add_module('embedding', m.embedding)
        self.add_module('pos_encoder', m.pos_encoder)
        self.add_module('transformer_encoder', m.transformer_encoder)
        self.add_module('dropout', m.dropout)
        self.add_module('fc', m.fc)
        self.d_model = m.d_model

    def forward(self, x):
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer_encoder(x)
        x = x.transpose(0, 1)
        return self.fc(x.mean(dim=1))


# Disable fused SDPA kernels — they save internal tensors in a format
# incompatible with saved_tensors_hooks, causing segfault.
import torch.backends.cuda
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

torch.manual_seed(42)
base = TransformerClassifier(
    vocab_size=10000, d_model=768, nhead=12,
    num_layers=12, num_classes=2, max_len=128, dropout=0.1,
)
model = Wrapper(base).cuda()
crit = nn.CrossEntropyLoss()

inp = torch.randint(0, 10000, (48, 128)).cuda()
lbl = torch.randint(0, 2, (48,)).cuda()

pack_count = [0]
unpack_count = [0]
offloaded_bytes = [0]

def pack_hook(t):
    pack_count[0] += 1
    offloaded_bytes[0] += t.nbytes
    return t.cpu()

def unpack_hook(t):
    unpack_count[0] += 1
    return t.cuda()

print('GPU before forward:', torch.cuda.memory_allocated() // 1024**2, 'MB')

model.train()
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    loss = crit(model(inp), lbl)
    print('GPU after forward (hook active):', torch.cuda.memory_allocated() // 1024**2, 'MB')
    print(f'  pack calls so far: {pack_count[0]},  offloaded: {offloaded_bytes[0]//1024**2} MB')
    loss.backward()

print('GPU after backward:', torch.cuda.memory_allocated() // 1024**2, 'MB')
print(f'pack calls total:   {pack_count[0]}')
print(f'unpack calls total: {unpack_count[0]}')
print(f'total offloaded to CPU: {offloaded_bytes[0]//1024**2} MB')

# 对比：不用 hook 时 forward 后的显存
torch.cuda.empty_cache()
torch.manual_seed(42)
base2 = TransformerClassifier(
    vocab_size=10000, d_model=768, nhead=12,
    num_layers=12, num_classes=2, max_len=128, dropout=0.1,
)
model2 = Wrapper(base2).cuda()
model2.train()
print('\n--- baseline (no hook) ---')
print('GPU before forward:', torch.cuda.memory_allocated() // 1024**2, 'MB')
loss2 = crit(model2(inp), lbl)
print('GPU after forward (no hook):', torch.cuda.memory_allocated() // 1024**2, 'MB')
loss2.backward()
print('GPU after backward:', torch.cuda.memory_allocated() // 1024**2, 'MB')

print('\nPASS')
