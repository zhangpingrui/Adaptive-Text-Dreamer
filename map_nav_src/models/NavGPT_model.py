from torch import nn
from transformers import BertConfig, BertPreTrainedModel

from .atd_encoder import ATDThoughtEncoder, NUM_QUERY_TOKENS
from .ops import extend_neg_masks, gen_seq_masks, pad_tensors_wgrad
from .vilmodel import BertAttention, BertCrossAttention, BertIntermediate, BertOutput


class ClsPrediction(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size, eps=1e-12),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs):
        return self.net(inputs)


class GraphLXRTXLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.visn_self_att = BertAttention(config)
        self.visn_inter = BertIntermediate(config)
        self.visn_output = BertOutput(config)
        self.visual_attention = BertCrossAttention(
            config.hidden_size, config.llm_ctx_size, config.num_attention_heads, config,
        )

    def forward(self, imagination, instruction_mask, views, graph_mask):
        views = self.visual_attention(views, imagination, instruction_mask)
        views = self.visn_self_att(views, graph_mask)
        return self.visn_output(self.visn_inter(views), views)


class StateGuidedGraphLayer(GraphLXRTXLayer):
    def __init__(self, config):
        super().__init__(config)
        self.state_ground_attention = BertCrossAttention(
            config.llm_ctx_size, config.llm_ctx_size, config.num_ground_attention_heads, config,
        )

    def forward(self, imagination, instruction_mask, views, graph_mask, state):
        imagination = self.state_ground_attention(state, imagination, instruction_mask)
        return super().forward(imagination, instruction_mask, views, graph_mask)


class GraphEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_ground_layers = config.num_ground_layers
        self.x_layers = nn.ModuleList(
            [StateGuidedGraphLayer(config) for _ in range(config.num_ground_layers)]
            + [GraphLXRTXLayer(config) for _ in range(config.num_x_layers - config.num_ground_layers)]
        )

    def forward(self, state, imagination, instruction_mask, views, view_mask, spatial_relations):
        instruction_mask = extend_neg_masks(instruction_mask)
        graph_mask = extend_neg_masks(view_mask) + spatial_relations
        for index, layer in enumerate(self.x_layers):
            if index < self.num_ground_layers:
                views = layer(imagination, instruction_mask, views, graph_mask, state)
            else:
                views = layer(imagination, instruction_mask, views, graph_mask)
        return views


class ImageEmbeddings(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        hidden = config.hidden_size
        self.vp_proj = nn.Sequential(
            nn.Linear(config.llm_ctx_size, hidden), nn.LayerNorm(hidden, eps=1e-12),
        )
        self.token_merge = nn.Conv1d(NUM_QUERY_TOKENS, 1, kernel_size=1)
        self.img_linear = nn.Linear(hidden, hidden)
        self.img_layer_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.loc_linear = nn.Linear(14, hidden)
        self.loc_layer_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.token_type_embeddings = nn.Embedding(2, hidden)
        self.layer_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        layer = nn.TransformerEncoderLayer(
            hidden, config.num_attention_heads, dim_feedforward=3072,
            dropout=config.hidden_dropout_prob, activation="gelu", batch_first=True, norm_first=True,
        )
        self.pano_encoder = nn.TransformerEncoder(
            layer, config.num_pano_layers, norm=nn.LayerNorm(hidden, eps=1e-12),
            enable_nested_tensor=False,
        )
        self.init_weights()

    def forward(self, view_tokens, locations, view_lengths):
        views = self.vp_proj(view_tokens)
        views = self.token_merge(views.reshape(-1, NUM_QUERY_TOKENS, self.config.hidden_size)).squeeze(1)
        views = pad_tensors_wgrad(views.split(view_lengths.tolist()))
        view_mask = gen_seq_masks(view_lengths)
        view_embeds = self.img_layer_norm(self.img_linear(views))
        location_embeds = self.loc_layer_norm(self.loc_linear(locations))
        view_type = self.token_type_embeddings.weight[1]
        panorama = self.dropout(self.layer_norm(view_embeds + location_embeds + view_type))
        return self.pano_encoder(panorama, src_key_padding_mask=~view_mask), view_mask


class NavATDGPTAction(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        hidden = config.hidden_size
        self.gmap_pos_embeddings = nn.Sequential(
            nn.Linear(7, hidden), nn.LayerNorm(hidden, eps=1e-12),
        )
        self.gmap_step_embeddings = nn.Embedding(100, hidden)
        self.global_encoder = GraphEncoder(config)
        self.sprel_linear = nn.Linear(1, 1)
        self.global_sap_head = ClsPrediction(hidden)
        self.init_weights()

    def forward(self, batch, state, imagination, instruction_mask):
        views = (batch["gmap_img_embeds"]
                 + self.gmap_step_embeddings(batch["gmap_step_ids"])
                 + self.gmap_pos_embeddings(batch["gmap_pos_fts"]))
        spatial_relations = self.sprel_linear(batch["gmap_pair_dists"].unsqueeze(-1)).squeeze(-1).unsqueeze(1)
        view_mask = batch["gmap_masks"]
        views = self.global_encoder(state, imagination, instruction_mask, views, view_mask, spatial_relations)
        logits = self.global_sap_head(views).squeeze(-1)
        return logits.masked_fill(batch["gmap_visited_masks"] | ~view_mask, float("-inf"))


class NavATDGPT(nn.Module):
    def __init__(self, args):
        super().__init__()
        config = BertConfig.from_pretrained(args.bert_model)
        for name in (
            "hidden_size", "num_attention_heads", "num_ground_attention_heads",
            "hidden_dropout_prob", "attention_probs_dropout_prob", "layer_norm_eps",
            "llm_ctx_size", "num_ground_layers", "num_x_layers", "num_pano_layers",
        ):
            setattr(config, name, getattr(args, name))

        self.img_embeddings = ImageEmbeddings(config)
        self.state_llm = ATDThoughtEncoder(args, args.state_qformer_ckpt_path)
        self.imagine_llm = ATDThoughtEncoder(args, args.imagine_qformer_ckpt_path)
        self.policy = NavATDGPTAction(config)

    def forward(self, rollout):
        return rollout(self)
