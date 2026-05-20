import torch
import torch.nn as nn

class Projector(nn.Module):
    """
    Dimension projection layer for feature-level distillation.
    Projects student hidden representations to match teacher dimension.
    """
    def __init__(self, student_dim: int, teacher_dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(student_dim, teacher_dim) // 2
        self.net = nn.Sequential(
            nn.Linear(student_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, teacher_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
