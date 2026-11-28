import torch
from torch.nn.utils.rnn import pad_sequence


def extend_neg_masks(mask):
    return (1.0 - mask[:, None, None, :].float()) * -10000.0


def gen_seq_masks(lengths):
    return torch.arange(lengths.max(), device=lengths.device)[None, :] < lengths[:, None]


def pad_tensors_wgrad(tensors):
    return pad_sequence(tensors, batch_first=True)
