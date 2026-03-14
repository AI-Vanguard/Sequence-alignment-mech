import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def attention(q,k,v):        # queries, keys, values
     d_k = q.shape[-1]
     scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)
     weights = F.softmax(scores, dim=-1)
     output = torch.matmul(weights, v)
     return output, weights

class MultiHeadAttention(nn.Module):
     def __init__(self, d_model, num_heads):
          super().__init__()
          assert d_model % num_heads == 0
          self.d_k = d_model // num_heads
          self.num_heads = num_heads

          self.W_q = nn.Linear(d_model, d_model)
          self.W_k = nn.Linear(d_model, d_model)
          self.W_v = nn.Linear(d_model, d_model)
          self.W_o = nn.Linear(d_model, d_model)

     def split_heads(self, x, batch_size):
          x = x.view(batch_size, -1, self.num_heads, self.d_k)
          return x.transpose(1, 2)  

     def forward(self, x):
          batch_size = x.shape[0]

          Q = self.split_heads(self.W_q(x), batch_size)
          K = self.split_heads(self.W_k(x), batch_size)
          V = self.split_heads(self.W_v(x), batch_size)

          out, weights = attention(Q, K, V)

          out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
          return self.W_o(out), weights

torch.manual_seed(42)
batch_size = 1
seq_len = 8
d_model = 64
num_heads = 4

x = torch.randn(batch_size, seq_len, d_model)

mha = MultiHeadAttention(d_model, num_heads)
output, weights = mha(x)

print(f"Input shape:  {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Weights shape: {weights.shape}")  

tokens = [f"t{i}" for i in range(seq_len)]
fig, axes = plt.subplots(1, num_heads, figsize=(16, 4))

for h in range(num_heads):
     w = weights[0, h].detach().numpy()  
     axes[h].imshow(w, cmap='Blues')
     axes[h].set_xticks(range(seq_len)); axes[h].set_xticklabels(tokens)
     axes[h].set_yticks(range(seq_len)); axes[h].set_yticklabels(tokens)
     axes[h].set_title(f"Head {h+1}")

plt.suptitle("how much each token attends to every other token")
plt.tight_layout()
plt.savefig("attention_weights.png")
print("Saved attention_weights.png")