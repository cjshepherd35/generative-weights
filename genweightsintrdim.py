import os
import torch
import torch.nn as nn
from torch.nn import functional as F
import math

device = 'cuda' if torch.cuda.is_available() else 'cpu'


try:
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()
except FileNotFoundError:
    print(f"Dataset not found at . Please adjust path or ensure dataset exists.")
    text = "Placeholder text to prevent crash if file not found. " * 100

print('device is: ', device)

# parameters to tweak
max_iters = 5_001
eval_iters = 100
eval_interval = 1_000
n_embed = 128
block_size = 32
batch_size = 12
learning_rate = 1e-3
n_head = 4
n_layer = 6  # scaled to 6 layers
dropout = 0.2

# intrinsic dimension adjustments
num_matrices = 2
percentweights = 0.3  # amount each layer updates of its assigned matrix

vocab_size = 400
num_merges = vocab_size - 256

tokens = text.encode("utf-8")
tokens = list(map(int, tokens))

def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i<len(ids)-1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i+= 2
        else:
            newids.append(ids[i])
            i+=1
    return newids

ids = list(tokens)
merges = {}
for i in range(num_merges):
    stats = get_stats(ids)
    if not stats:  # safety
        break
    pair = max(stats, key=stats.get)
    idx = 256 + i
    ids = merge(ids, pair, idx)
    merges[pair] = idx

print("merged")
print('len: ',len(ids))

vocab = {idx: bytes([idx]) for idx in range(256)}
for (p0,p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]
    
def decode(ids):
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors='replace')
    return text

def encode(text):
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        idx = merges[pair]
        tokens = merge(tokens, pair, idx)
    return tokens

data = torch.tensor(encode(text), dtype = torch.long)
n = int(0.9*len(data))
train_data = data[:n]
test_data = data[n:]

torch.manual_seed(1337)

def get_batch(split):
    data = train_data if split == 'train' else test_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x,y = x.to(device), y.to(device)
    return x,y

class ProceduralLinear(nn.Module):
    """
    Memory-less procedural linear layer.
    Generates weights on the fly based on a coordinate grid (i, j) 
    using a deterministic hash and combines them with sparse overrides.
    """
    def __init__(self, in_features, out_features, seed=0, sparsity=0.05, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.seed = seed
        self.sparsity = sparsity
        
        num_elements = in_features * out_features
        self.num_sparse = int(num_elements * sparsity)
        
        # Override weights
        self.override_values = nn.Parameter(torch.Tensor(self.num_sparse))
        limit = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.override_values, -limit, limit)
        
        # Select random distinct indices for sparse overrides
        flat_indices = torch.randperm(num_elements)[:self.num_sparse]
        flat_indices, _ = torch.sort(flat_indices)
        self.register_buffer('override_indices', flat_indices)
        
        # Density mask for branchless combination
        mask = torch.zeros(num_elements, dtype=torch.bool)
        mask[flat_indices] = True
        mask = mask.view(out_features, in_features)
        self.register_buffer('mask', mask)
        
        if bias:
            self.biases = nn.Parameter(torch.Tensor(out_features))
            bound = 1 / math.sqrt(in_features)
            nn.init.uniform_(self.biases, -bound, bound)
        else:
            self.register_parameter('biases', None)

    def get_procedural_weights(self, device, dtype):
        i = torch.arange(self.out_features, device=device).view(-1, 1)
        j = torch.arange(self.in_features, device=device).view(1, -1)
        
        x = (i * self.in_features + j + self.seed).to(torch.int64)
        
        # Better mixing to destroy sequential correlation (32-bit MurmurHash3 avalanche)
        x ^= (x >> 16)
        x = (x * 0x85ebca6b) & 0xFFFFFFFF
        x ^= (x >> 13)
        x = (x * 0xc2b2ae35) & 0xFFFFFFFF
        x ^= (x >> 16)
        
        # Normalize to [0, 1) and scale to PyTorch default bounds
        u = x.to(dtype) / 4294967296.0
        limit = 1.0 / math.sqrt(self.in_features)
        W_procedural = u * (2 * limit) - limit
        return W_procedural

    def forward(self, x):
        device = x.device
        dtype = x.dtype
        
        # 1. Generate Procedural Weights memory-less
        W_procedural = self.get_procedural_weights(device, dtype)
        
        # 2. Reconstruct dense overriding weights from values
        Override_W = torch.zeros(self.out_features * self.in_features, device=device, dtype=dtype)
        Override_W.scatter_(0, self.override_indices, self.override_values)
        Override_W = Override_W.view(self.out_features, self.in_features)
        
        # 3. Branchless Selection Final_W = (Mask * Override_W) + ((1 - Mask) * Procedural_W)
        mask_f = self.mask.to(dtype)
        Final_W = (mask_f * Override_W) + ((1.0 - mask_f) * W_procedural)
        
        return F.linear(x, Final_W, self.biases)

class MultiheadAttentionBatch(nn.Module):
    """Refactored multihead attention to use individual ProceduralLinear layers."""
    def __init__(self, n_embed, n_head, layer_idx, sparsity=0.05):
        super().__init__()
        self.num_heads = n_head
        self.head_size = n_embed // n_head
        
        seed_base = layer_idx * 1000
        self.query = ProceduralLinear(n_embed, n_embed, seed=seed_base+1, sparsity=sparsity, bias=False)
        self.key = ProceduralLinear(n_embed, n_embed, seed=seed_base+2, sparsity=sparsity, bias=False)
        self.value = ProceduralLinear(n_embed, n_embed, seed=seed_base+3, sparsity=sparsity, bias=False)
        self.proj = ProceduralLinear(n_embed, n_embed, seed=seed_base+4, sparsity=sparsity, bias=False)
        # self.proj = nn.Linear(n_embed, n_embed)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        
        out = wei @ v 
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForward(nn.Module):
    #it works here to use subset of updateable weights.
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4*n_embed),
            nn.ReLU(), 
            nn.Linear(4*n_embed, n_embed), 
            # nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

# class FeedForward(nn.Module):
#     def __init__(self, n_embed, layer_idx, sparsity=0.05):
#         super().__init__()
#         seed_base = layer_idx * 1000 + 500
#         self.up = ProceduralLinear(n_embed, 4 * n_embed, seed=seed_base+1, sparsity=sparsity, bias=False)
#         self.down = ProceduralLinear(4 * n_embed, n_embed, seed=seed_base+2, sparsity=sparsity, bias=False)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x):
#         x = self.up(x)
#         x = F.relu(x)
#         x = self.down(x)
#         x = self.dropout(x)
#         return x

class Block(nn.Module):
    def __init__(self, n_embed, n_head, layer_idx, sparsity=0.05):
        super().__init__()
        self.sa = MultiheadAttentionBatch(n_embed, n_head, layer_idx, sparsity)
        # self.ffwd = FeedForward(n_embed, layer_idx, sparsity)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
        
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed) 
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        
        sparsity = percentweights # using percentweights from hyperparams
        
        self.blocks = nn.Sequential(*[
            Block(n_embed, n_head, i, sparsity) 
            for i in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embed) 
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        b,t = idx.shape
        token_embed = self.token_embedding_table(idx)
        pos_embed = self.position_embedding_table(torch.arange(t, device=device))
        x = pos_embed + token_embed
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            b,t,c = logits.shape
            logits = logits.view(b*t,c)
            targets = targets.view(b*t)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:,-1,:]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x,y = get_batch(split)
            logits, loss = model(x,y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

model = Transformer()
total_params = sum(p.numel() for p in model.parameters())
print('size of model (intrinsic dimensions adapted):', total_params)

m = model.to(device)
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if not iter % eval_interval:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=200)[0].tolist()))
