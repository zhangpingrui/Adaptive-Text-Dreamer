"""Entry point for Stage 2 policy training in Matterport3D."""

import json

from .data_utils import annotation_path
from .parser import parse_args


def dataset_paths(args):
    data_dir = args.root_dir / "R2R"
    anno_dir = args.root_dir / args.dataset.upper() / "annotations"
    paths = {
        split: annotation_path(anno_dir, args.dataset, split)
        for split in args.splits
    }
    if not args.test:
        paths["train"] = annotation_path(anno_dir, args.dataset, "train")
    if args.aug:
        paths["aug"] = args.aug

    connectivity = data_dir / "connectivity"
    candidates = data_dir / "annotations" / "scanvp_candidates.json"
    features = data_dir / "features" / "MP3D_eva_clip_g_can.lmdb" / "data.mdb"
    required = list(paths.values()) + [candidates, features, args.state_qformer_ckpt_path,
                                       args.imagine_qformer_ckpt_path]
    if args.resume_file:
        required.append(args.resume_file)
    if args.dataset == "reverie":
        required.append(anno_dir / "BBoxes.json")
    missing = [str(path) for path in required if not path.is_file()]
    if not connectivity.is_dir():
        missing.append(str(connectivity))
    if missing:
        raise SystemExit("Required files are missing:\n  " + "\n  ".join(missing))
    return paths, connectivity, candidates, features.parent


def build_envs(args, paths, rank):
    from r2r.data_utils import construct_instrs, load_obj2vps
    from r2r.env import NavigationData, R2RNavBatch
    from utils.data import ImageFeaturesDB

    annotations, connectivity, candidates, feature_dir = paths
    features = ImageFeaturesDB(str(feature_dir), args.image_feat_size)
    navigation = NavigationData(connectivity, candidates)
    obj2vps = None
    if args.dataset == "reverie":
        obj2vps = load_obj2vps(args.root_dir / "REVERIE" / "annotations" / "BBoxes.json")

    envs = {}
    for split, path in annotations.items():
        items = construct_instrs(path, limit=50 if split == "val_train_seen" else None)
        partition = (rank, args.world_size) if split in args.splits else None
        envs[split] = R2RNavBatch(
            features, items, navigation, batch_size=args.batch_size, angle_feat_size=args.angle_feat_size,
            seed=args.seed + rank, name=split, sel_data_idxs=partition, obj2vps=obj2vps,
        )
    return envs


def evaluate(args, agent, envs, rank, write_predictions=False):
    from utils.distributed import gather_predictions

    scores = {}
    for split in args.splits:
        env = envs[split]
        predictions = gather_predictions(agent.predict(env), args.world_size)
        if rank != 0:
            continue
        if split != "test":
            scores[split] = env.eval_metrics(predictions)[0]
        if write_predictions:
            pred_dir = args.output_dir / "preds"
            pred_dir.mkdir(parents=True, exist_ok=True)
            with (pred_dir / f"submit_{split}.json").open("w") as file:
                json.dump(predictions, file, indent=2)
    if rank == 0:
        print(json.dumps(scores, indent=2), flush=True)
    return scores


def train(args, agent, envs, rank, start):
    from tensorboardX import SummaryWriter

    ckpt_dir = args.output_dir / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(args.output_dir / "logs"))
    best_split = "val_unseen" if "val_unseen" in args.splits else args.splits[0]
    try:
        for step in range(start + 1, args.iters + 1):
            split = "aug" if args.aug and step % 2 == 0 else "train"
            loss = agent.train_step(envs[split])
            if rank == 0:
                writer.add_scalar("train/loss", loss, step)
                if step == start + 1 or step % min(100, args.log_every) == 0:
                    print(f"Step {step}/{args.iters}  loss={loss:.4f}", flush=True)
            if step % args.log_every != 0 and step != args.iters:
                continue
            scores = evaluate(args, agent, envs, rank)
            if rank == 0:
                for name, metrics in scores.items():
                    for metric, value in metrics.items():
                        writer.add_scalar(f"{name}/{metric}", value, step)
                spl = scores[best_split]["spl"]
                if spl >= agent.best_spl:
                    agent.best_spl = spl
                    agent.save(step, ckpt_dir / f"best_{best_split}")
                agent.save(step, ckpt_dir / "latest_dict")
    finally:
        if rank == 0:
            writer.close()


def main():
    args = parse_args()
    paths = dataset_paths(args)

    import torch
    import torch.distributed as dist

    from utils.distributed import init_distributed
    from utils.misc import set_random_seed

    if not torch.cuda.is_available():
        raise SystemExit("ATD policy training and evaluation require a CUDA GPU.")
    rank, args.world_size, device = init_distributed()

    try:
        from r2r.agent import GMapNavATDAgent

        set_random_seed(args.seed + rank)
        envs = build_envs(args, paths, rank)
        agent = GMapNavATDAgent(args, device)
        start = 0
        if args.resume_file:
            loaded_step = agent.load(args.resume_file, restore_optimizer=args.resume_optimizer)
            if args.resume_optimizer:
                start = loaded_step
        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            config_file = "evaluation_args.json" if args.test else "training_args.json"
            with (args.output_dir / config_file).open("w") as file:
                json.dump(vars(args), file, indent=2, default=str)

        if args.test:
            scores = evaluate(args, agent, envs, rank, write_predictions=True)
            if rank == 0 and scores:
                with (args.output_dir / "metrics.json").open("w") as file:
                    json.dump(scores, file, indent=2)
        else:
            train(args, agent, envs, rank, start)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
