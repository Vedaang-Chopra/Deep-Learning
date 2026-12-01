"""KL-divergence losses for teacher-student distillation."""

import torch
from torch.nn import functional as F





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


def reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """Return mean KL(student || teacher) over all non-vocabulary positions."""
    student_log_probs, teacher_log_probs = _log_probs(student_logits, teacher_logits)
    student_probs = student_log_probs.exp()
    tokenwise_kl = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
    return tokenwise_kl.mean()


def forward_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """Return mean KL(teacher || student) over all non-vocabulary positions."""
    student_log_probs, teacher_log_probs = _log_probs(student_logits, teacher_logits)
    teacher_probs = teacher_log_probs.exp()
    tokenwise_kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    return tokenwise_kl.mean()
