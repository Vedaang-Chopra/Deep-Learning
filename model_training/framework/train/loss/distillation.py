"""KL-divergence losses for teacher-student distillation."""

import torch
from torch.nn import functional as F





def _reduce_loss(loss, mask=None, reduction="mean"):
    if mask is not None:
        if mask.shape != loss.shape:
            raise ValueError("Loss and mask shapes must match.")
        mask = mask.bool()
        loss = loss.masked_fill(~mask, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        count = loss.numel() if mask is None else mask.sum()
        if count == 0:
            raise ValueError("No valid response tokens.")
        return loss.sum() / count
    raise ValueError(f"Invalid reduction: {reduction}")

def _log_probs(student_logits: torch.Tensor, teacher_logits: torch.Tensor):
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Student and teacher logits must have the same shape; "
            f"got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )

    # Compute the divergence in fp32 even when model forwards use bf16/fp16.
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    return student_log_probs, teacher_log_probs

def reverse_kl(student_logits, teacher_logits, mask=None, reduction="mean"):
    s, t = _log_probs(student_logits, teacher_logits)
    tokenwise_kl = (s.exp() * (s - t)).sum(dim=-1)
    return _reduce_loss(tokenwise_kl, mask, reduction)

def forward_kl(student_logits, teacher_logits, mask=None, reduction="mean"):
    s, t = _log_probs(student_logits, teacher_logits)
    tokenwise_kl = (t.exp() * (t - s)).sum(dim=-1)
    return _reduce_loss(tokenwise_kl, mask, reduction)

