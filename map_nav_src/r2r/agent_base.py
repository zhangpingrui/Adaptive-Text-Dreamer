from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel


class ATDSeq2SeqAgent:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self._build_model(args)

        self.model = self.NavATDGPT
        if args.world_size > 1 and not args.test:
            self.model = DistributedDataParallel(
                self.NavATDGPT, device_ids=[device.index], broadcast_buffers=False,
                find_unused_parameters=True,
            )

        self.criterion = nn.CrossEntropyLoss(ignore_index=args.ignoreid, reduction="sum")
        self.optimizer = None
        self.best_spl = float("-inf")
        if not args.test:
            self.optimizer = torch.optim.AdamW(
                self.NavATDGPT.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            )

    @torch.no_grad()
    def predict(self, env):
        self.NavATDGPT.eval()
        self.env = env
        self.feedback = "argmax"
        self.env.reset_epoch()
        results = {}
        for _ in range(0, self.env.size(), self.env.batch_size):
            trajectories, _ = self.rollout(self.NavATDGPT)
            for traj in trajectories:
                results[traj["instr_id"]] = {"instr_id": traj["instr_id"], "trajectory": traj["path"]}
        return list(results.values())

    def _dagger_loss(self, model):

        self.feedback = "teacher"
        _, loss = self.rollout(model, train_ml=0.2)
        self.feedback = "sample"
        _, sampled_loss = self.rollout(model, train_ml=1.0)
        return loss + sampled_loss

    def train_step(self, env):
        self.env = env
        self.NavATDGPT.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model(self._dagger_loss)
        loss.backward()
        nn.utils.clip_grad_norm_(self.NavATDGPT.parameters(), 40.0)
        self.optimizer.step()
        return loss.detach().item()

    def save(self, iteration, path):
        state = {
            name: param.detach() for name, param in self.NavATDGPT.named_parameters()
            if param.requires_grad
        }
        temporary = path.with_name(path.name + ".tmp")
        torch.save({
            "NavGPT": {
                "iteration": iteration,
                "best_spl": self.best_spl,
                "state_dict": state,
                "optimizer": self.optimizer.state_dict(),
            }
        }, temporary)
        temporary.replace(path)

    def load(self, path, restore_optimizer=False):
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)["NavGPT"]
        weights = {
            name.removeprefix("module."): value
            for name, value in checkpoint["state_dict"].items()
        }
        required = {
            name for name, param in self.NavATDGPT.named_parameters()
            if param.requires_grad
        }
        legacy_unused = {"img_embeddings.nav_type_embedding.weight"}
        for branch in ("state_llm", "imagine_llm"):
            legacy_unused.update(f"{branch}.vp_pos_embeddings.{layer}.{param}"
                                 for layer in (0, 1) for param in ("weight", "bias"))
        missing = required.difference(weights)
        unexpected = weights.keys() - self.NavATDGPT.state_dict().keys() - legacy_unused
        if missing or unexpected:
            raise ValueError(
                f"Policy weights in {path} do not match this configuration. "
                f"Missing keys: {sorted(missing)}. Unexpected keys: {sorted(unexpected)}."
            )
        self.NavATDGPT.load_state_dict(weights, strict=False)
        if restore_optimizer:
            if legacy_unused.intersection(weights):
                raise ValueError("Resume this checkpoint without --resume_optimizer to initialize a new optimizer.")
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.best_spl = checkpoint.get("best_spl", float("-inf"))
        if "iteration" in checkpoint:
            return checkpoint["iteration"]
        return checkpoint["epoch"] - 1
