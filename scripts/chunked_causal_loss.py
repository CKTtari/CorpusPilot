"""Exact causal cross-entropy in activation-checkpointed token chunks."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _backbone_and_head(model):
    """Return the transformer body and LM head across base and PEFT wrappers."""
    wrapped_base = getattr(model, 'base_model', None)
    candidate = getattr(wrapped_base, 'model', None) if wrapped_base is not None else None
    candidate = candidate or model
    backbone = getattr(candidate, 'model', None)
    if backbone is None or not hasattr(backbone, 'forward'):
        backbone = candidate
    head = getattr(candidate, 'lm_head', None) or getattr(model, 'lm_head', None)
    if head is None:
        raise AttributeError('Causal language model has no lm_head')
    return backbone, head


def causal_loss(model, input_ids, chunk_size=64):
    if input_ids.ndim != 2 or input_ids.shape[1] < 2 or chunk_size < 1:
        raise ValueError('Expected a batch of sequences with at least two tokens')
    backbone, head = _backbone_and_head(model)
    output = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
    hidden = output.last_hidden_state[:, :-1, :]
    targets = input_ids[:, 1:]

    def chunk_loss(hidden_chunk, target_chunk):
        logits = head(hidden_chunk).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_chunk.reshape(-1), reduction='sum')

    total = None
    for start in range(0, targets.shape[1], chunk_size):
        hs = hidden[:, start:start + chunk_size, :]
        ys = targets[:, start:start + chunk_size]
        value = (checkpoint(chunk_loss, hs, ys, use_reentrant=False)
                 if torch.is_grad_enabled() else chunk_loss(hs, ys))
        total = value if total is None else total + value
    return total / targets.numel()
