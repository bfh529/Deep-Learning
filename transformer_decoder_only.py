import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerDecoderOnly(nn.Module):
    def __init__(self, num_layers, hidden_size, output_size, dropout):
        super(TransformerDecoderOnly, self).__init__()
        self.decoder_layers = nn.ModuleList([DecoderLayer(hidden_size, dropout) for _ in range(num_layers)])
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        for layer in self.decoder_layers:
            x = layer(x)
        x = self.linear(x)
        x = F.log_softmax(x, dim=-1)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, hidden_size, dropout):
        super(DecoderLayer, self).__init__()
        self.self_attn = nn.MultiHeadAttention(hidden_size, hidden_size, dropout=dropout)
        self.feed_forward = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.self_attn(x, x, x)[0]
        x = self.dropout(x)
        x = F.relu(self.feed_forward(x))
        x = self.dropout(x)
        return x
