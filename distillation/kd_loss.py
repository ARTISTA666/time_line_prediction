import torch
import torch.nn as nn
import torch.nn.functional as F

class KDLoss(nn.Module):
    """
    Triple Knowledge Distillation Loss for Time Series Forecasting.

    L_total = lambda1 * L_output + lambda2 * L_feat + lambda3 * L_temp

    - L_output: Output-level MSE alignment
    - L_feat: Patch Embedding feature alignment
    - L_temp: Temporal relation alignment (core innovation)
    """
    def __init__(self, lambda_out=0.5, lambda_feat=0.3, lambda_temp=0.2):
        super().__init__()
        self.lambda_out = lambda_out
        self.lambda_feat = lambda_feat
        self.lambda_temp = lambda_temp
        self.mse = nn.MSELoss()

    def forward(self, student_pred, teacher_pred,
                student_patch_embed=None, teacher_patch_embed=None,
                teacher_attn_map=None):
        """
        Args:
            student_pred: [B, H, D] Student prediction
            teacher_pred: [B, H, D] Teacher prediction (detached)
            student_patch_embed: [B, N, d_s] or None
            teacher_patch_embed: [B, N, d_t] or None
            teacher_attn_map: [B, N, N] or None
        Returns:
            loss: scalar
            losses: dict of individual losses
        """
        losses = {}

        # 1. Output-level distillation
        loss_out = self.mse(student_pred, teacher_pred.detach())
        losses["output"] = loss_out.item()

        # 2. Feature-level distillation (patch embedding alignment)
        loss_feat = torch.tensor(0.0, device=student_pred.device)
        if student_patch_embed is not None and teacher_patch_embed is not None:
            loss_feat = F.mse_loss(
                student_patch_embed,
                teacher_patch_embed.detach()
            )
            losses["feat"] = loss_feat.item()

        # 3. Temporal relation distillation (core innovation)
        loss_temp = torch.tensor(0.0, device=student_pred.device)
        if student_patch_embed is not None and teacher_attn_map is not None:
            # Normalize student patch embeddings
            student_norm = F.normalize(student_patch_embed, dim=-1)
            # Compute pairwise cosine similarity (student's "attention")
            student_sim = student_norm @ student_norm.transpose(-2, -1)
            # Align with teacher attention map
            loss_temp = F.mse_loss(
                student_sim,
                teacher_attn_map.detach()
            )
            losses["temp"] = loss_temp.item()

        # Total loss
        total = (
            self.lambda_out * loss_out +
            self.lambda_feat * loss_feat +
            self.lambda_temp * loss_temp
        )
        losses["total"] = total.item()

        return total, losses
