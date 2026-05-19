import torch
import torch.nn as nn
import torch.nn.functional as F


class SchemaEncoder(nn.Module):
    def __init__(
        self,
        in_dim=49,
        cond_dim=256,
        hidden_dim=256,
        dropout=0.1,
        out_scale=1.0,
    ):
        super().__init__()
        self.out_scale = out_scale

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, cond_dim)

        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(cond_dim)

        # mild init for stability
        nn.init.xavier_uniform_(self.fc1.weight, gain=0.5)
        nn.init.zeros_(self.fc1.bias)

        nn.init.xavier_uniform_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)

        nn.init.xavier_uniform_(self.fc3.weight, gain=0.3)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = self.fc1(x)
        x = F.silu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = F.silu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.out_norm(x)
        x = x * self.out_scale
        return x