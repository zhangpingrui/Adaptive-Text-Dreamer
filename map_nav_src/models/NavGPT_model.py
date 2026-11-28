import math

import torch
from torch import nn
from transformers import BertConfig, BertPreTrainedModel

from .atd_encoder import ATDThoughtEncoder
from .ops import create_transformer_encoder, extend_neg_masks, gen_seq_masks, pad_tensors_wgrad
from .vilmodel import BertAttention, BertGroundAttention, BertIntermediate, BertOutput, BertXAttention

BertLayerNorm = nn.LayerNorm


def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


class ClsPrediction(nn.Module):
    def __init__(self, hidden_size, input_size=None):
        super().__init__()
        if input_size is None:
            input_size = hidden_size
        self.net = nn.Sequential(nn.Linear(input_size, hidden_size),
                                 nn.ReLU(),
                                 BertLayerNorm(hidden_size, eps=1e-12),
                                 nn.Linear(hidden_size, 1))

    def forward(self, x):
        return self.net(x)


class GraphLayer(nn.Module):
    '''
    Graph Layer without crossmodal attention with language
    '''
    def __init__(self, config):
        super().__init__()

        # Visn self-att and FFN layer
        self.visn_self_att = BertAttention(config)
        self.visn_inter = BertIntermediate(config)
        self.visn_output = BertOutput(config)

    def forward(
        self, visn_feats, visn_attention_mask,
        graph_sprels=None
    ):

        if graph_sprels is not None:
            visn_attention_mask = visn_attention_mask + graph_sprels
        visn_att_output = self.visn_self_att(visn_feats, visn_attention_mask)[0]

        visn_inter_output = self.visn_inter(visn_att_output)
        visn_output = self.visn_output(visn_inter_output, visn_att_output)

        return visn_output


class GraphLXRTXLayer(nn.Module):
    '''
    Graph Layer with crossmodal attention with language
    '''
    def __init__(self, config):
        super().__init__()

        # Lang self-att and FFN layer
        if config.use_lang2visn_attn:
            self.lang_self_att = BertAttention(config)
            self.lang_inter = BertIntermediate(config)
            self.lang_output = BertOutput(config)

        # Visn self-att and FFN layer
        self.visn_self_att = BertAttention(config)
        self.visn_inter = BertIntermediate(config)
        self.visn_output = BertOutput(config)

        # The cross attention layer
        self.visual_attention = BertXAttention(config, ctx_dim=config.llm_ctx_size)

    def forward(
        self, lang_feats, lang_attention_mask, visn_feats, visn_attention_mask,
        graph_sprels=None, layer_index=None
    ):
        visn_att_output = self.visual_attention(
            visn_feats, lang_feats, ctx_att_mask=lang_attention_mask
        )[0]

        if graph_sprels is not None:
            visn_attention_mask = visn_attention_mask + graph_sprels
        visn_att_output = self.visn_self_att(visn_att_output, visn_attention_mask)[0]

        visn_inter_output = self.visn_inter(visn_att_output)
        visn_output = self.visn_output(visn_inter_output, visn_att_output)

        return visn_output

    def forward_lang2visn(
        self, lang_feats, lang_attention_mask, visn_feats, visn_attention_mask,
    ):
        lang_att_output = self.visual_attention(
            lang_feats, visn_feats, ctx_att_mask=visn_attention_mask
        )[0]
        lang_att_output = self.lang_self_att(
            lang_att_output, lang_attention_mask
        )[0]
        lang_inter_output = self.lang_inter(lang_att_output)
        lang_output = self.lang_output(lang_inter_output, lang_att_output)
        return lang_output


class DoubleGraphLXRTXLayer(nn.Module):
    '''
    Graph Layer with crossmodal attention with language
    '''
    def __init__(self, config):
        super().__init__()

        # Lang self-att and FFN layer
        if config.use_lang2visn_attn:
            self.lang_self_att = BertAttention(config)
            self.lang_inter = BertIntermediate(config)
            self.lang_output = BertOutput(config)

        # Visn self-att and FFN layer
        self.visn_self_att = BertAttention(config)
        self.visn_inter = BertIntermediate(config)
        self.visn_output = BertOutput(config)

        # The cross attention layer
        self.visual_attention = BertXAttention(config, ctx_dim=config.llm_ctx_size)

        self.state_ground_attention = BertGroundAttention(config, ctx_dim=config.llm_ctx_size)   # first q, second kv

    def forward(
        self, imagine_lang_feats, imagine_lang_attention_mask, state_lang_feats, state_lang_attention_mask, visn_feats, visn_attention_mask,
        graph_sprels=None, layer_index=None
    ):
        # [2, 39, 2048]  [2, 7, 768]
        grouned_imagine_output = self.state_ground_attention(
            state_lang_feats, imagine_lang_feats, ctx_att_mask=imagine_lang_attention_mask, layer_index=layer_index
        )[0]    # [2, 39, 2048]

        visn_att_output = self.visual_attention(
            visn_feats, grouned_imagine_output, ctx_att_mask=imagine_lang_attention_mask
        )[0]

        if graph_sprels is not None:
            visn_attention_mask = visn_attention_mask + graph_sprels
        visn_att_output = self.visn_self_att(visn_att_output, visn_attention_mask)[0]

        visn_inter_output = self.visn_inter(visn_att_output)
        visn_output = self.visn_output(visn_inter_output, visn_att_output)

        return visn_output

    def forward_lang2visn(
        self, lang_feats, lang_attention_mask, visn_feats, visn_attention_mask,
    ):
        lang_att_output = self.visual_attention(
            lang_feats, visn_feats, ctx_att_mask=visn_attention_mask
        )[0]
        lang_att_output = self.lang_self_att(
            lang_att_output, lang_attention_mask
        )[0]
        lang_inter_output = self.lang_inter(lang_att_output)
        lang_output = self.lang_output(lang_inter_output, lang_att_output)
        return lang_output


class GASAEncoder(nn.Module):
    '''
    Graph aware self-attention encoder
    '''
    def __init__(self, config):
        super().__init__()
        self.num_x_layers = config.num_x_layers
        self.x_layers = nn.ModuleList(
            [GraphLayer(config) for _ in range(self.num_x_layers)]
        )

    def forward(self, img_embeds, img_masks, graph_sprels=None):
        extended_img_masks = extend_neg_masks(img_masks) # (N, 1(H), 1(L_q), L_v)
        for layer_module in self.x_layers:
            img_embeds = layer_module(
                img_embeds, extended_img_masks,
                graph_sprels=graph_sprels
            )
        return img_embeds


class GACAEncoder(nn.Module):
    '''
    Graph aware cross-attention encoder
    '''
    def __init__(self, config):
        super().__init__()
        self.num_x_layers = config.num_x_layers
        self.x_layers = nn.ModuleList(
            [GraphLXRTXLayer(config) for _ in range(self.num_x_layers)]
        )

    def forward(self, txt_embeds, txt_masks, img_embeds, img_masks, graph_sprels=None):
        extended_txt_masks = extend_neg_masks(txt_masks)
        extended_img_masks = extend_neg_masks(img_masks) # (N, 1(H), 1(L_q), L_v)
        for layer_module in self.x_layers:
            img_embeds = layer_module(
                txt_embeds, extended_txt_masks,
                img_embeds, extended_img_masks,
                graph_sprels=graph_sprels
            )
        return img_embeds


class GADoubleCAEncoder(nn.Module):
    '''
    Graph aware cross-attention encoder
    '''
    def __init__(self, config):
        super().__init__()
        self.inverse = config.inverse
        self.add_si = config.add_si
        self.num_x_layers = config.num_x_layers
        self.num_ground_layers = config.num_ground_layers
        self.x_layers = nn.ModuleList(
            [DoubleGraphLXRTXLayer(config) for _ in range(self.num_ground_layers)] +
            [GraphLXRTXLayer(config) for _ in range(self.num_x_layers-self.num_ground_layers)]
        )

    def forward(self, imagine_txt_embeds, imagine_txt_masks, state_txt_embeds, state_txt_masks, img_embeds, img_masks, graph_sprels=None):
        extended_imagine_txt_masks = extend_neg_masks(imagine_txt_masks)
        extended_state_txt_masks = extend_neg_masks(state_txt_masks)
        extended_img_masks = extend_neg_masks(img_masks) # (N, 1(H), 1(L_q), L_v)

        i = 0
        for layer_module in self.x_layers:
            if i < self.num_ground_layers:
                if self.inverse:
                    img_embeds = layer_module(
                        state_txt_embeds, extended_state_txt_masks,
                        imagine_txt_embeds, extended_imagine_txt_masks,
                        img_embeds, extended_img_masks,
                        graph_sprels=graph_sprels,
                        layer_index=i
                    )
                    i += 1
                else:
                    img_embeds = layer_module(
                        imagine_txt_embeds, extended_imagine_txt_masks,
                        state_txt_embeds, extended_state_txt_masks,
                        img_embeds, extended_img_masks,
                        graph_sprels=graph_sprels,
                        layer_index=i
                    )
                    i += 1
            else:
                if self.add_si:
                    add_txt_embeds = imagine_txt_embeds + state_txt_embeds
                    img_embeds = layer_module(
                        add_txt_embeds, extended_imagine_txt_masks,
                        img_embeds, extended_img_masks,
                        graph_sprels=graph_sprels
                    )
                    i += 1
                else:
                    img_embeds = layer_module(
                        imagine_txt_embeds, extended_imagine_txt_masks,
                        img_embeds, extended_img_masks,
                        graph_sprels=graph_sprels
                    )
                    i += 1
        # import pdb; pdb.set_trace()
        return img_embeds


class ImageEmbeddings(BertPreTrainedModel):
    def __init__(self, args):
        config = BertConfig.from_pretrained(args.bert_model)
        # Now, iterate over the arguments and update the pre_config
        for arg in vars(args):
            value = getattr(args, arg)
            setattr(config, arg, value)
        super().__init__(config)

        self.single_action_head = config.single_action_head
        self.vp_proj = nn.Sequential(
            nn.Linear(config.llm_ctx_size, config.hidden_size),
            BertLayerNorm(config.hidden_size, eps=1e-12)
        )
        if config.llm_token_merge == 'linear':
            self.llm_token_merge = 'linear'
            self.token_merge = nn.Conv1d(in_channels=32, out_channels=1, kernel_size=1, bias=True)
        elif config.llm_token_merge == 'mean':
            self.llm_token_merge = 'mean'
            self.token_merge = nn.AvgPool1d(32)

        # merging CLIP CLS token and LLM image embedding
        self.use_clip_img_emb = config.use_clip_img_emb
        if self.use_clip_img_emb:
            self.img_linear = nn.Linear(config.image_feat_size + config.hidden_size, config.hidden_size)
        else:
            self.img_linear = nn.Linear(config.hidden_size, config.hidden_size)
        self.img_layer_norm = BertLayerNorm(config.hidden_size, eps=1e-12)
        self.loc_linear = nn.Linear(2*(config.angle_feat_size + 3), config.hidden_size)
        self.loc_layer_norm = BertLayerNorm(config.hidden_size, eps=1e-12)

        if config.obj_feat_size > 0 and config.obj_feat_size != config.image_feat_size:
            self.obj_linear = nn.Linear(config.obj_feat_size, config.hidden_size)
            self.obj_layer_norm = BertLayerNorm(config.hidden_size, eps=1e-12)
        else:
            self.obj_linear = self.obj_layer_norm = None

        # 0: navigable viewpoint, 1: object
        self.nav_type_embedding = nn.Embedding(2, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(2, config.hidden_size)

        # tf naming convention for layer norm
        self.layer_norm = BertLayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        if config.num_pano_layers > 0:
            self.pano_encoder = create_transformer_encoder(
                config, config.num_pano_layers, norm=True
            )
        else:
            self.pano_encoder = None

        self.init_weights()

    def forward(self, batch):
        return self.forward_per_step(
                batch['view_cls_fts'], batch['view_llm_fts'], batch.get('obj_img_fts'), batch['loc_fts'],
                batch.get('nav_types'), batch['view_lens'], batch.get('obj_lens')
            )


    def forward_per_step(
        self, view_cls_fts, view_llm_fts, obj_img_fts, loc_fts, nav_types, view_lens, obj_lens
    ):
        device = view_llm_fts.device
        has_obj = obj_img_fts is not None

        # project view llm image tokens to hidden size
        view_llm_fts = self.vp_proj(view_llm_fts)                           # (N * 32, C)
        n_batch_views = view_llm_fts.size(0) // 32

        # merge 32 view image tokens for each view
        if self.llm_token_merge == 'linear':
            view_llm_fts = view_llm_fts.reshape(n_batch_views, 32, -1)      # (N, 32, C)
            view_llm_fts = self.token_merge(view_llm_fts).squeeze(1)        # (N, C)
        elif self.llm_token_merge == 'mean':
            view_llm_fts = view_llm_fts.reshape(n_batch_views, -1, 32)      # (N, C, 32)
            view_llm_fts = self.token_merge(view_llm_fts).squeeze(-1)       # (N, C)

        view_llm_fts = torch.split(view_llm_fts, view_lens.tolist(), 0)
        view_llm_fts = pad_tensors_wgrad(view_llm_fts)                      # (B, N_max, C)

        if self.use_clip_img_emb:
            view_img_fts = torch.cat([view_cls_fts, view_llm_fts], 2)
        else:
            view_img_fts = view_llm_fts

        view_img_embeds = self.img_layer_norm(
            self.img_linear(view_img_fts)
        )
        if has_obj:
            if self.obj_linear is None:
                obj_img_embeds = self.img_layer_norm(
                    self.img_linear(obj_img_fts)
                )
            else:
                obj_img_embeds = self.obj_layer_norm(
                    self.obj_linear(obj_img_fts)
                )
            img_embeds = []
            for view_embed, obj_embed, view_len, obj_len in zip(
                view_img_embeds, obj_img_embeds, view_lens, obj_lens
            ):
                if obj_len > 0:
                    img_embeds.append(torch.cat([view_embed[:view_len], obj_embed[:obj_len]], 0))
                else:
                    img_embeds.append(view_embed[:view_len])
            img_embeds = pad_tensors_wgrad(img_embeds)
            pano_lens = view_lens + obj_lens
        else:
            img_embeds = view_img_embeds
            pano_lens = view_lens

        if not self.single_action_head:
            # view image embeddings only if single action head is not used
            pano_embeds = img_embeds + \
                          self.loc_layer_norm(self.loc_linear(loc_fts.reshape(img_embeds.shape[0], -1, 14))) + \
                          self.token_type_embeddings(torch.ones(1, 1).long().to(device))
                        #   self.nav_type_embedding(nav_types) + \
            pano_embeds = self.layer_norm(pano_embeds)
        else:
            pano_embeds = img_embeds
        pano_embeds = self.dropout(pano_embeds)

        pano_masks = gen_seq_masks(pano_lens)
        if self.pano_encoder is not None:
            pano_embeds = self.pano_encoder(
                pano_embeds, src_key_padding_mask=pano_masks.logical_not()
            )
        return pano_embeds, pano_masks


class NavATDGPTAction(BertPreTrainedModel):
    def __init__(self, args):
        config = BertConfig.from_pretrained(args.bert_model)
        # Now, iterate over the arguments and update the pre_config
        for arg in vars(args):
            value = getattr(args, arg)
            if value is not None:
                setattr(config, arg, value)
        super().__init__(config)

        self.gmap_pos_embeddings = nn.Sequential(
            nn.Linear(config.angle_feat_size + 3, config.hidden_size),
            BertLayerNorm(config.hidden_size, eps=1e-12)
        )
        self.gmap_step_embeddings = nn.Embedding(100, config.hidden_size)

        if config.global_cross_attn:
            self.global_cross_attn = True
            self.global_encoder = GADoubleCAEncoder(config)
        else:
            self.global_cross_attn = False
            self.global_encoder = GASAEncoder(config)

        if config.graph_sprels:
            self.sprel_linear = nn.Linear(1, 1)
        else:
            self.sprel_linear = None

        self.global_sap_head = ClsPrediction(config.hidden_size)

        # Whether to fuse local actions
        if config.fusion != 'global':
            self.local_encoder = GACAEncoder(config)
            self.local_sap_head = ClsPrediction(config.hidden_size)
            self.sap_fuse_linear = ClsPrediction(config.hidden_size, input_size=config.hidden_size*2)
        else:
            self.local_encoder = None

        self.init_weights()




    def forward_per_step(
        self,
        imagine_txt_embeds, imagine_txt_masks,
        state_txt_embeds, state_txt_masks,
        gmap_img_embeds, gmap_step_ids, gmap_pos_fts,
        gmap_masks, gmap_pair_dists, gmap_visited_masks, gmap_vpids,
        pano_embeds, pano_masks, vp_cand_vpids
    ):
        batch_size = imagine_txt_embeds.size(0)

        # global branch
        gmap_embeds = gmap_img_embeds + \
                      self.gmap_step_embeddings(gmap_step_ids) + \
                      self.gmap_pos_embeddings(gmap_pos_fts)

        if self.sprel_linear is not None:
            graph_sprels = self.sprel_linear(
                gmap_pair_dists.unsqueeze(3)).squeeze(3).unsqueeze(1)
        else:
            graph_sprels = None

        if self.global_cross_attn:
            gmap_embeds = self.global_encoder(
                imagine_txt_embeds, imagine_txt_masks,
                state_txt_embeds, state_txt_masks,
                gmap_embeds, gmap_masks,
                graph_sprels=graph_sprels
            )
        else:
            gmap_embeds = self.global_encoder(
                gmap_embeds, gmap_masks,
                graph_sprels=graph_sprels
            )

        if self.local_encoder:  # not this

            # local branch
            vp_embeds = self.local_encoder(imagine_txt_embeds, imagine_txt_masks, pano_embeds, pano_masks)

            # navigation logits
            fuse_weights = torch.sigmoid(self.sap_fuse_linear(
                torch.cat([gmap_embeds[:, 0], vp_embeds[:, 0]], 1)
            ))

            global_logits = self.global_sap_head(gmap_embeds).squeeze(2) * fuse_weights
            global_logits.masked_fill_(gmap_visited_masks, -float('inf'))
            global_logits.masked_fill_(gmap_masks.logical_not(), -float('inf'))

            local_logits = self.local_sap_head(vp_embeds).squeeze(2) * (1 - fuse_weights)
            local_logits.masked_fill_(pano_masks.logical_not(), -float('inf'))

            # fusion
            fused_logits = torch.clone(global_logits)
            fused_logits[:, 0] += local_logits[:, 0]   # stop
            for i in range(batch_size):
                visited_nodes = set([vp for vp, mask in zip(gmap_vpids[i], gmap_visited_masks[i]) if mask])
                tmp = {}
                bw_logits = 0
                for j, cand_vpid in enumerate(vp_cand_vpids[i]):
                    if j > 0:
                        if cand_vpid in visited_nodes:
                            bw_logits += local_logits[i, j]
                        else:
                            tmp[cand_vpid] = local_logits[i, j]
                for j, vp in enumerate(gmap_vpids[i]):
                    if j > 0 and vp not in visited_nodes:
                        if vp in tmp:
                            fused_logits[i, j] += tmp[vp]
                        else:
                            fused_logits[i, j] += bw_logits
        else:
            global_logits = self.global_sap_head(gmap_embeds).squeeze(2)
            global_logits.masked_fill_(gmap_visited_masks, -float('inf'))
            global_logits.masked_fill_(gmap_masks.logical_not(), -float('inf'))
            vp_embeds = None
            local_logits = None
            fused_logits = None

        outs = {
            'gmap_embeds': gmap_embeds,
            'vp_embeds': vp_embeds,
            'global_logits': global_logits,
            'local_logits': local_logits,
            'fused_logits': fused_logits,
        }
        return outs


    def forward(self, batch):
        return self.forward_per_step(
                batch['imagine_text_embeds'], batch['imagine_text_masks'],
                batch['state_text_embeds'], batch['state_text_masks'],
                batch['gmap_img_embeds'], batch['gmap_step_ids'], batch['gmap_pos_fts'],
                batch['gmap_masks'], batch['gmap_pair_dists'], batch['gmap_visited_masks'], batch['gmap_vpids'],
                batch['vp_img_embeds'], batch['vp_masks'], batch['vp_cand_vpids']
            )


class NavATDGPT(nn.Module):
    def __init__(self, config):
        super().__init__()

        if config.single_action_head:
            print("[INFO] Using single action head, setting global_cross_attn to False, num_x_layers to 1, and num_pano_layers to 0.")
            config.global_cross_attn = False
            config.num_x_layers = 1
            config.num_pano_layers = 0

        self.img_embeddings = ImageEmbeddings(config)
        self.state_llm = ATDThoughtEncoder(config, config.state_qformer_ckpt_path)
        self.imagine_llm = ATDThoughtEncoder(config, config.imagine_qformer_ckpt_path)
        self.policy = NavATDGPTAction(config)

    def forward(self, mode, batch):
        if mode == "train":
            return batch(self)
        if mode == "thought":
            return self.forward_thought_per_step(batch)
        if mode == "action":
            return self.policy(batch)
        if mode == "panorama":
            return self.img_embeddings(batch)
        raise ValueError(f"Unknown navigation mode: {mode}")

    def forward_thought_per_step(self, batch, **kwargs):
        '''
        dict_keys(['view_embeds', 'output_text', 'instruct_text_embeds', 'instruct_text_masks', 'loss'])
        'view_embeds': [224, 2048]
        'output_text': None
        'instruct_text_embeds': [2, 39, 2048]
        'instruct_text_masks': [2, 39]
        'loss': None
        '''
        inputs = (batch["view_img_fts"], batch["loc_fts"],
                  batch["qformer_text_inputs"], batch["text_inputs"])
        return self.state_llm(*inputs), self.imagine_llm(*inputs)
