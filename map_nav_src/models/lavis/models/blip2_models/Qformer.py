"""
 * Copyright (c) 2023, salesforce.com, inc.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 * For the license, see ../../LICENSE.txt or https://opensource.org/licenses/BSD-3-Clause
 * By Junnan Li
 * Based on huggingface code base
 * https://github.com/huggingface/transformers/blob/v4.15.0/src/transformers/models/bert
"""

import torch
from torch import nn

from ....ops import extend_neg_masks
from ....vilmodel import Attention, AttentionOutput, BertIntermediate, BertOutput


class BertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.word_embeddings = nn.Embedding(config.vocab_size, hidden, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).unsqueeze(0))

    def forward(self, token_ids, queries):
        text = self.word_embeddings(token_ids) + self.position_embeddings(self.position_ids[:, :token_ids.size(1)])
        return self.dropout(self.LayerNorm(torch.cat((queries, text), dim=1)))


class BertAttention(nn.Module):
    def __init__(self, config, context_size):
        super().__init__()
        hidden = config.hidden_size
        self.self = Attention(hidden, context_size, config.num_attention_heads, config.attention_probs_dropout_prob)
        self.output = AttentionOutput(hidden, config)

    def forward(self, states, context, mask=None):
        return self.output(self.self(states, context, mask), states)


class BertLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.attention = BertAttention(config, config.hidden_size)
        self.crossattention = BertAttention(config, config.encoder_width) if index % 2 == 0 else None
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)
        self.intermediate_query = BertIntermediate(config)
        self.output_query = BertOutput(config)

    def forward(self, states, mask, images, num_queries):
        states = self.attention(states, states, mask)
        queries, text = states[:, :num_queries], states[:, num_queries:]
        if self.crossattention is not None:
            queries = self.crossattention(queries, images)
        queries = self.output_query(self.intermediate_query(queries), queries)
        text = self.output(self.intermediate(text), text)
        return torch.cat((queries, text), dim=1)


class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(BertLayer(config, index) for index in range(config.num_hidden_layers))

    def forward(self, states, mask, images, num_queries):
        for layer in self.layer:
            states = layer(states, mask, images, num_queries)
        return states


class BertModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)

    def forward(self, token_ids, text_mask, queries, images):
        states = self.embeddings(token_ids, queries)
        query_mask = text_mask.new_ones(queries.shape[:2])
        mask = extend_neg_masks(torch.cat((query_mask, text_mask), dim=1)).to(states.dtype)
        return self.encoder(states, mask, images, queries.size(1))
