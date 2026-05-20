import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from .kd_loss import KDLoss
from .projector import Projector

class KDTrainer:
    """
    Knowledge Distillation Trainer.
    Distills a frozen teacher model into a student model
    using triple alignment loss.
    """

    def __init__(self, teacher, student, device,
                 lambda_out=0.5, lambda_feat=0.3, lambda_temp=0.2,
                 lr=1e-3, projector=None):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.device = device
        self.kd_loss = KDLoss(lambda_out, lambda_feat, lambda_temp)
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(), lr=lr
        )
        self.projector = projector
        if self.projector is not None:
            self.projector = self.projector.to(device)

        self.teacher.eval()  # freeze teacher

    def train_epoch(self, train_loader):
        self.student.train()
        total_loss = 0
        loss_components = {"output": 0, "feat": 0, "temp": 0}

        for batch_x, batch_y in tqdm(train_loader, desc="KD Training"):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)

            self.optimizer.zero_grad()

            # Teacher forward (no grad, detached)
            with torch.no_grad():
                teacher_pred = self.teacher(batch_x)

            # Student forward
            student_pred = self.student(batch_x)

            # Extract patch embeddings (if available)
            student_patch = getattr(self.student, "last_patch_embed", None)
            teacher_patch = getattr(self.teacher, "last_patch_embed", None)
            teacher_attn = getattr(self.teacher, "last_attn_map", None)

            # Project student features if needed
            if student_patch is not None and self.projector is not None:
                student_patch = self.projector(student_patch)

            # Compute KD loss
            loss, losses = self.kd_loss(
                student_pred, teacher_pred,
                student_patch_embed=student_patch,
                teacher_patch_embed=teacher_patch,
                teacher_attn_map=teacher_attn,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            for k in loss_components:
                loss_components[k] += losses.get(k, 0)

        n = len(train_loader)
        avg_loss = {k: v / n for k, v in loss_components.items()}
        avg_loss["total"] = total_loss / n
        return avg_loss

    def evaluate(self, val_loader):
        self.student.eval()
        self.teacher.eval()
        total_mse = 0

        with torch.no_grad():
            for batch_x, batch_y in tqdm(val_loader, desc="Eval"):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                pred = self.student(batch_x)
                total_mse += nn.MSELoss()(pred, batch_y).item()

        return total_mse / len(val_loader)

    def train(self, train_loader, val_loader, epochs=50):
        best_mse = float("inf")
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_mse = self.evaluate(val_loader)

            print(f"Epoch {epoch+1}/{epochs}")
            print(f"  Train: {train_loss}")
            print(f"  Val MSE: {val_mse:.6f}")

            if val_mse < best_mse:
                best_mse = val_mse
                torch.save(self.student.state_dict(), "best_student.pth")
                print(f"  ** Saved best model (MSE: {val_mse:.6f})")

        return best_mse
