import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    block_size: int = 512 # context length maximum
    batch_size: int = 12
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    hidden_dim: int = n_embd
    head_size: int = n_embd // n_head
    dropout: float = 0.1

# define single head attention
class SingleHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.key = nn.Linear(config.hidden_dim, config.head_size)
        self.query = nn.Linear(config.hidden_dim, config.head_size)
        self.value = nn.Linear(config.hidden_dim, config.head_size)

        self.register_buffer("tril",torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        batch_size, seq_length, hidden_dim = x.size()
        k = self.key(x)  # (batch_size, seq_length, head_size)
        q = self.query(x) # (batch_size, seq_length, head_size)
        v = self.value(x) # (batch_size, seq_length, head_size)

        weight = q @ k.transpose(-2, -1) / math.sqrt(self.head_size) # (batch_size, seq_length, seq_length)
        weight = weight.masked_fill(self.tril[:seq_length, :seq_length] == 0, float('-inf'))
        weight = F.softmax(weight, dim=-1)
        weight = self.dropout(weight)
        out = weight @ v # (batch_size, seq_length, head_size)
        return out

#define multi head attention
class MultiHeadAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.heads = nn.ModuleList([SingleHeadAttention(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self,x):
        output = torch.cat([h(x) for h in self.heads], dim=-1) #(batch_size, seq_length, heads*head_size)
        output = self.proj(output)
        output = self.dropout(output)
        return output

#define feed forward network
class FeedForward(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.hidden_dim, 4*config.hidden_dim),
            nn.GELU(),
            nn.Linear(4*config.hidden_dim, config.hidden_dim),
            nn.Dropout(config.dropout)
        )
    
    def forward(self,x):
        return self.net(x)
 
#define Block
class Block(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.multiheadattention = MultiHeadAttention(config)
        self.feedforward = FeedForward(config)
        self.ln1 = nn.LayerNorm()

    
    def forward(self,x):
        x = x + self.multiheadattention(x)
        x = x + self.feedforward(x)
        return x