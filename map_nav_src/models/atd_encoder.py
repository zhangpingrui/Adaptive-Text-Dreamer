"""Frozen State Estimation and Imagination branches for ATD policy training."""

from contextlib import nullcontext

import torch
from torch import nn
from transformers import BertConfig, BertTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

from .lavis.models.blip2_models.Qformer import BertLMHeadModel
from .ops import gen_seq_masks, pad_tensors_wgrad

SPECIAL_TOKENS = ["[IMG]", "[/IMG]", "<image>", "[INST]", "[/INST]"]


class VisionLayerNorm(nn.LayerNorm):
    """Apply the InstructBLIP layer normalization in float32."""

    def forward(self, features):
        return super().forward(features.float()).to(features.dtype)


class Blip2NavEncoder(nn.Module):
    """InstructBLIP modules used with precomputed EVA-CLIP-g patch features."""

    def __init__(self, args, checkpoint_path):
        super().__init__()
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True, mmap=True)
        weights = dict(checkpoint.get("model", checkpoint))
        # Accept the original Stage 1 format as well as the released weights.
        weights.pop("t5_model.decoder.embed_tokens.weight", None)

        self.tokenizer = BertTokenizer.from_pretrained(args.bert_model, truncation_side="left")
        self.tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        qformer_config = BertConfig.from_pretrained(args.bert_model)
        qformer_config.vocab_size = len(self.tokenizer)
        qformer_config.encoder_width = args.image_feat_size
        qformer_config.add_cross_attention = True
        qformer_config.cross_attention_freq = 2
        qformer_config.query_length = 32
        self.Qformer = BertLMHeadModel(qformer_config)
        self.Qformer.cls = None
        self.query_tokens = nn.Parameter(torch.empty(1, 32, qformer_config.hidden_size))
        self.ln_vision = VisionLayerNorm(args.image_feat_size)

        self.t5_tokenizer = T5TokenizerFast.from_pretrained(args.t5_model, truncation_side="left")
        self.t5_tokenizer.add_special_tokens(
            {"bos_token": "[DEC]", "additional_special_tokens": SPECIAL_TOKENS}
        )
        t5_config = T5Config.from_pretrained(args.t5_model)
        t5_config.dense_act_fn = "gelu"
        if t5_config.d_model != args.llm_ctx_size:
            raise ValueError(f"{args.t5_model} has hidden size {t5_config.d_model}, expected {args.llm_ctx_size}")
        self.t5_model = T5EncoderModel.from_pretrained(
            args.t5_model, config=t5_config, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).float()
        self.t5_model.resize_token_embeddings(len(self.t5_tokenizer))
        self.t5_proj = nn.Linear(qformer_config.hidden_size, t5_config.d_model)

        expected_keys = set(self.state_dict())
        branch_keys = {name for name in expected_keys if not name.startswith("t5_model.")}
        branch_keys.add("t5_model.encoder.embed_tokens.weight")
        missing = branch_keys.difference(weights)
        if missing:
            raise ValueError(f"{checkpoint_path} is missing ATD weights: {', '.join(sorted(missing))}")
        self.load_state_dict({name: weights[name] for name in branch_keys}, strict=False)
        self.requires_grad_(False)


class ATDThoughtEncoder(nn.Module):
    """Encode candidate observations and the instruction into navigation latents."""

    def __init__(self, args, checkpoint_path):
        super().__init__()
        self.qformer_pos_emb = args.qformer_pos_emb
        self.vp_pos_embeddings = nn.Sequential(
            nn.Linear(args.angle_feat_size * 2 + 6, 768),
            nn.LayerNorm(768, eps=1e-12),
        )
        # Match BERT initialization for the optional viewpoint projection.
        nn.init.normal_(self.vp_pos_embeddings[0].weight, std=0.02)
        nn.init.zeros_(self.vp_pos_embeddings[0].bias)
        self.Blip2InstructNav = Blip2NavEncoder(args, checkpoint_path)

    def forward(self, images, loc_feats, qformer_text_inputs, text_inputs):
        model = self.Blip2InstructNav
        fp16 = torch.cuda.amp.autocast(dtype=torch.float16) if images.is_cuda else nullcontext()
        with fp16:
            image_embeds = model.ln_vision(images)

        query_tokens = model.query_tokens.expand(images.shape[0], -1, -1)
        if self.qformer_pos_emb:
            query_tokens = query_tokens + self.vp_pos_embeddings(loc_feats).unsqueeze(1)

        qformer_inputs = model.tokenizer(
            qformer_text_inputs, padding=True, truncation=True,
            max_length=model.Qformer.config.max_position_embeddings, return_tensors="pt",
        ).to(images.device)
        query_mask = torch.ones(query_tokens.shape[:2], dtype=torch.long, device=images.device)
        image_mask = torch.ones(image_embeds.shape[:2], dtype=torch.long, device=images.device)
        query_output = model.Qformer.bert(
            qformer_inputs.input_ids,
            attention_mask=torch.cat((query_mask, qformer_inputs.attention_mask), dim=1),
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_mask,
            return_dict=True,
        )
        image_tokens = model.t5_proj(query_output.last_hidden_state[:, :query_tokens.size(1)])

        bf16 = torch.cuda.amp.autocast(dtype=torch.bfloat16) if images.is_cuda else nullcontext()
        with bf16:
            tokens = model.t5_tokenizer(
                text_inputs, padding=True, truncation=True, max_length=1024, return_tensors="pt",
            ).to(images.device)
            inputs_embeds = model.t5_model.get_input_embeddings()(tokens.input_ids)
            image_indices = tokens.input_ids == model.t5_tokenizer.convert_tokens_to_ids("<image>")
            image_tokens = image_tokens.flatten(0, 1).to(inputs_embeds.dtype)
            if image_indices.sum().item() != image_tokens.size(0):
                raise ValueError("The prompt and candidate features contain different numbers of image tokens.")
            inputs_embeds[image_indices] = image_tokens
            hidden = model.t5_model.encoder(
                inputs_embeds=inputs_embeds, attention_mask=tokens.attention_mask, return_dict=True,
            ).last_hidden_state

        start_id = model.t5_tokenizer.convert_tokens_to_ids("[INST]")
        end_id = model.t5_tokenizer.convert_tokens_to_ids("[/INST]")
        instruction_states = []
        for row, mask, states in zip(tokens.input_ids, tokens.attention_mask, hidden):
            starts = (row == start_id).nonzero(as_tuple=True)[0]
            ends = (row == end_id).nonzero(as_tuple=True)[0]
            start = starts[0].item() + 1 if starts.numel() else 1
            end = ends[0].item() if ends.numel() else mask.sum().item()
            if end <= start:
                start = 0
                end = mask.sum().item()
            instruction_states.append(states[start:end])

        lengths = torch.tensor([states.size(0) for states in instruction_states], device=images.device)
        return {
            "view_embeds": hidden[image_indices],
            "instruct_text_embeds": pad_tensors_wgrad(instruction_states),
            "instruct_text_masks": gen_seq_masks(lengths),
        }
