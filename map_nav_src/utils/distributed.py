import os
from datetime import timedelta

import torch
import torch.distributed as dist


def init_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world_size == 1:
        return 0, world_size, device
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    return dist.get_rank(), world_size, device


def gather_predictions(predictions, world_size):
    if world_size == 1:
        return predictions
    groups = [None] * world_size
    dist.all_gather_object(groups, predictions)
    return [prediction for group in groups for prediction in group]
