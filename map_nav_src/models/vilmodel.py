import math

import torch
from torch import nn
from transformers.activations import ACT2FN


class Attention(nn.Module):
    def __init__(self, hidden_size, context_size, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(context_size, hidden_size)
        self.value = nn.Linear(context_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor):
        return tensor.unflatten(-1, (self.num_heads, self.head_size)).transpose(1, 2)

    def forward(self, states, context, mask):
        query = self._split_heads(self.query(states))
        key = self._split_heads(self.key(context))
        value = self._split_heads(self.value(context))
        scores = query @ key.transpose(-1, -2) / math.sqrt(self.head_size)
        if mask is not None:
            scores = scores + mask
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return (weights @ value).transpose(1, 2).reshape_as(states)


class AttentionOutput(nn.Module):
    def __init__(self, hidden_size, config):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, context, residual):
        return self.LayerNorm(residual + self.dropout(self.dense(context)))


class BertAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.self = Attention(hidden, hidden, config.num_attention_heads, config.attention_probs_dropout_prob)
        self.output = AttentionOutput(hidden, config)

    def forward(self, states, mask):
        return self.output(self.self(states, states, mask), states)


class BertCrossAttention(nn.Module):
    def __init__(self, hidden_size, context_size, num_heads, config):
        super().__init__()
        self.att = Attention(hidden_size, context_size, num_heads, config.attention_probs_dropout_prob)
        self.output = AttentionOutput(hidden_size, config)

    def forward(self, states, context, mask):
        return self.output(self.att(states, context, mask), states)


class BertIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, states):
        return self.activation(self.dense(states))


class BertOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, states, residual):
        return self.LayerNorm(residual + self.dropout(self.dense(states)))
