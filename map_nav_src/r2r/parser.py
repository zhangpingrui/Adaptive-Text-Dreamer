import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or evaluate ATD on discrete Matterport3D.")
    parser.add_argument("--root_dir", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "outputs" / "r2r")
    parser.add_argument("--dataset", type=str.lower, choices=["r2r", "r4r", "reverie"], default="r2r")
    parser.add_argument("--test", action="store_true", help="Evaluate a trained Stage 2 policy")
    parser.add_argument("--splits", nargs="+", help="Validation or evaluation splits")
    parser.add_argument("--submit", action="store_true", help="Write R2R test predictions")
    parser.add_argument("--detailed_output", action="store_true")
    parser.add_argument("--resume_file", type=Path, help="Stage 2 policy checkpoint")
    parser.add_argument("--resume_optimizer", action="store_true")
    parser.add_argument("--aug", type=Path, help="PREVALENT augmentation JSON")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per GPU")
    parser.add_argument("--iters", type=int, default=200000, help="Total optimizer steps")
    parser.add_argument("--log_every", type=int, default=2500, help="Steps between evaluations")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--ml_weight", type=float, default=0.2, help="Teacher-forced rollout loss weight")
    parser.add_argument("--expert_policy", choices=["spl", "ndtw"], default="spl")
    parser.add_argument("--max_action_steps", type=int, default=15)
    parser.add_argument("--model_type", choices=["flant5xl", "flant5xxl"], default="flant5xl")
    parser.add_argument("--bert_model", default="bert-base-uncased", help="Hugging Face ID or local directory")
    parser.add_argument("--t5_model", help="Hugging Face ID or local directory for the selected Flan-T5 backbone")
    parser.add_argument("--stage1_dir", type=Path, default=REPO_ROOT / "checkpoints" / "stage1")
    parser.add_argument("--state_qformer_ckpt_path", type=Path)
    parser.add_argument("--imagine_qformer_ckpt_path", type=Path)
    parser.add_argument("--num_ground_layers", type=int, help="Number of state-guided cross-attention layers")
    parser.add_argument("--num_x_layers", type=int, default=4, help="Total number of graph-policy layers")
    parser.add_argument("--num_pano_layers", type=int, default=2)
    parser.add_argument("--qformer_pos_emb", action="store_true")
    parser.add_argument("--act_visited_nodes", action="store_true")
    parser.add_argument("--fusion", choices=["global", "local", "dynamic"], default="global")
    parser.add_argument("--llm_token_merge", choices=["linear", "mean"], default="linear")
    parser.add_argument("--use_clip_img_emb", action="store_true")

    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.iters < 1 or args.log_every < 1:
        parser.error("--batch_size, --iters and --log_every must be positive")
    if not 1 <= args.max_action_steps <= 99:
        parser.error("--max_action_steps must be between 1 and 99")
    if args.ml_weight < 0:
        parser.error("--ml_weight must be nonnegative")
    if args.dataset != "r2r" and not args.test:
        parser.error("Stage 2 training uses R2R. Use --test for R4R and REVERIE evaluation.")
    if args.test and args.resume_file is None:
        parser.error("--test requires --resume_file")
    if args.resume_optimizer and (args.test or args.resume_file is None):
        parser.error("--resume_optimizer requires a training run with --resume_file")
    if args.submit and (not args.test or args.dataset != "r2r" or args.splits):
        parser.error("--submit requires --test on R2R and selects the test split")
    if args.aug and args.test:
        parser.error("--aug is only used during training")
    if args.num_ground_layers is not None and args.num_ground_layers < 0:
        parser.error("--num_ground_layers must be nonnegative")

    is_xl = args.model_type == "flant5xl"
    args.t5_model = args.t5_model or ("google/flan-t5-xl" if is_xl else "google/flan-t5-xxl")
    args.llm_ctx_size = 2048 if is_xl else 4096
    if args.num_ground_layers is None:
        args.num_ground_layers = 4 if is_xl else 1
    if args.num_x_layers < max(1, args.num_ground_layers):
        parser.error("--num_x_layers must be positive and at least --num_ground_layers")
    args.state_qformer_ckpt_path = args.state_qformer_ckpt_path or (
        args.stage1_dir / f"{args.model_type}-state.pth"
    )
    args.imagine_qformer_ckpt_path = args.imagine_qformer_ckpt_path or (
        args.stage1_dir / f"{args.model_type}-imagination.pth"
    )
    if args.splits and any(not name.startswith("val_") for name in args.splits):
        parser.error("--splits takes validation split names. Use --submit for R2R test predictions.")
    if args.submit:
        args.splits = ["test"]
    elif args.splits is None:
        args.splits = ["val_seen", "val_unseen"] if args.test else ["val_train_seen", "val_seen", "val_unseen"]

    args.image_feat_size = 1408
    args.angle_feat_size = 4
    args.obj_feat_size = 0
    args.hidden_size = 768
    args.num_attention_heads = 12
    args.num_ground_attention_heads = 16
    args.attention_probs_dropout_prob = 0.1
    args.hidden_dropout_prob = 0.1
    args.layer_norm_eps = 1e-12
    args.ignoreid = -100
    args.global_cross_attn = True
    args.graph_sprels = True
    args.enc_full_graph = True
    args.use_lang2visn_attn = False
    args.single_action_head = False
    args.inverse = False
    args.add_si = False
    return args
