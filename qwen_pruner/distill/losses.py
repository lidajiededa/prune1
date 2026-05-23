from __future__ import annotations

import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_logits: torch.Tensor,
    kd_mask: torch.Tensor,
    temperature: float,
    ce_weight: float,
    kd_weight: float,
    chunk_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute CE + top-k teacher KL without materializing a second full logits tensor."""

    shifted_logits = student_logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    shifted_mask = kd_mask

    ce_total = student_logits.new_zeros(())
    kd_total = student_logits.new_zeros(())
    token_total = student_logits.new_zeros(())

    seq_len = shifted_logits.shape[1]
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        logits_chunk = shifted_logits[:, start:end, :].float()
        labels_chunk = shifted_labels[:, start:end]
        mask_chunk = shifted_mask[:, start:end]

        valid = (labels_chunk != -100) & mask_chunk
        valid_count = valid.sum()
        if valid_count.item() == 0:
            continue

        ce = F.cross_entropy(
            logits_chunk.reshape(-1, logits_chunk.shape[-1]),
            labels_chunk.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(labels_chunk)
        ce_total = ce_total + (ce * valid).sum()

        student_log_probs = F.log_softmax(logits_chunk / temperature, dim=-1)
        gathered = torch.gather(student_log_probs, -1, topk_indices[:, start:end, :])
        teacher_probs = F.softmax(topk_logits[:, start:end, :].to(logits_chunk.device) / temperature, dim=-1)
        kd = -(teacher_probs * gathered).sum(dim=-1) * (temperature * temperature)
        kd_total = kd_total + (kd * valid).sum()
        token_total = token_total + valid_count.to(token_total.dtype)

    denom = token_total.clamp_min(1.0)
    ce_loss = ce_total / denom
    kd_loss = kd_total / denom
    loss = ce_weight * ce_loss + kd_weight * kd_loss
    metrics = {
        "ce_loss": float(ce_loss.detach().cpu()),
        "kd_loss": float(kd_loss.detach().cpu()),
        "tokens": float(token_total.detach().cpu()),
    }
    return loss, metrics
