"""
exp/exp_distillation.py — Knowledge Distillation experiment for time series forecasting.

Extends TSLib's Exp_Basic framework.
Use via: python run.py --task_name kd_distillation ...
"""

import torch
import torch.nn as nn
from torch import optim
import os, time, json
import numpy as np
from exp.exp_basic import Exp_Basic
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate
from distillation.teacher_wrapper import TeacherWrapper
from distillation.kd_loss import KDLoss
from distillation.projector import Projector

class Exp_Distillation(Exp_Basic):
    def __init__(self, args):
        self.student_model = None
        super().__init__(args)

    def _build_model(self):
        """Build student model for distillation."""
        model = self.model_dict[self.args.model](self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _build_teacher(self, checkpoint_path):
        """Load pre-trained teacher model."""
        model = self.model_dict[self.args.model](self.args).float()
        model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        wrapped = TeacherWrapper(model).to(self.device)
        wrapped.eval()
        # Freeze teacher
        for p in wrapped.parameters():
            p.requires_grad = False
        return wrapped

    def _get_data(self, flag):
        from data_provider.data_factory import data_provider
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def train(self, setting):
        teacher_path = getattr(self.args, 'teacher_path', None)
        if teacher_path is None:
            raise ValueError('--teacher_path is required for distillation')
        
        strategy = getattr(self.args, 'kd_strategy', 'combined')

        # Load data
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        # Load teacher
        teacher = self._build_teacher(teacher_path)
        print(f'Teacher loaded: {sum(p.numel() for p in teacher.parameters()):,} params')

        # Setup student (self.model)
        student = self.model
        student_params = sum(p.numel() for p in student.parameters())
        print(f'Student ({self.args.model}): {student_params:,} params')

        # Distillation loss weights
        if strategy == 'output-only':
            lambdas = (1.0, 0.0, 0.0)
        elif strategy == 'feat-only':
            lambdas = (0.0, 1.0, 0.0)
        elif strategy == 'combined':
            lambdas = (
                self.args.kd_lambda_out or 0.5,
                self.args.kd_lambda_feat or 0.3,
                self.args.kd_lambda_temp or 0.2
            )
        else:
            raise ValueError(f'Unknown strategy: {strategy}')

        kd_loss_fn = KDLoss(*lambdas)
        
        # Projector for feature alignment
        projector = None
        if lambdas[1] > 0:
            teacher_dim = self.args.d_model  # PatchTST hidden dim
            projector = Projector(
                student_dim=self.args.d_model,
                teacher_dim=teacher_dim,
                hidden_dim=max(self.args.d_model, teacher_dim) // 2
            ).to(self.device)

        optimizer = self._select_optimizer()
        mse_loss = nn.MSELoss()

        path = os.path.join(self.args.checkpoints, f'kd_{setting}')
        os.makedirs(path, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        for epoch in range(self.args.train_epochs):
            student.train()
            total_kd_loss = 0

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                optimizer.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Teacher forward (detached)
                with torch.no_grad():
                    teacher_pred = teacher(batch_x, batch_x_mark, None, batch_y_mark)
                    teacher_patch = teacher.get_patch_embed()
                    teacher_attn = teacher.get_attn_map(layer=-1)
                    teacher.clear_hooks()

                # Student forward
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).to(self.device)
                student_pred = student(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # Get student patch embeddings (if available)
                student_patch = getattr(student, 'last_patch_embed', None)
                if student_patch is not None and projector is not None:
                    student_patch = projector(student_patch)

                # Compute KD loss
                f_dim = -1 if self.args.features == 'MS' else 0
                student_pred_out = student_pred[:, -self.args.pred_len:, f_dim:]
                teacher_pred_out = teacher_pred[:, -self.args.pred_len:, f_dim:]

                kd_loss, _ = kd_loss_fn(
                    student_pred_out, teacher_pred_out,
                    student_patch_embed=student_patch,
                    teacher_patch_embed=teacher_patch,
                    teacher_attn_map=teacher_attn,
                )

                # Also add ground-truth MSE
                gt_loss = mse_loss(student_pred_out, batch_y[:, -self.args.pred_len:, f_dim:].to(self.device))
                total_loss = kd_loss + gt_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                total_kd_loss += total_loss.item()

            # Validation
            val_loss = self._vali(student, vali_loader, mse_loss)
            print(f'Epoch {epoch+1}/{self.args.train_epochs} | '
                  f'Train: {total_kd_loss/len(train_loader):.6f} | '
                  f'Val: {val_loss:.6f}')

            early_stopping(val_loss, student, path)
            if early_stopping.early_stop:
                print('Early stopping')
                break

            adjust_learning_rate(optimizer, epoch+1, self.args)

        # Test
        best_model_path = os.path.join(path, 'checkpoint.pth')
        if os.path.exists(best_model_path):
            student.load_state_dict(torch.load(best_model_path))
        test_mse, test_mae = self._test(student, test_loader, mse_loss)

        # Save results
        json.dump({
            'strategy': strategy, 'student': self.args.model,
            'teacher_params': sum(p.numel() for p in teacher.parameters()),
            'student_params': student_params,
            'test_mse': float(test_mse), 'test_mae': float(test_mae),
            'lambdas': lambdas,
        }, open(os.path.join(path, 'results.json'), 'w'), indent=2)

        return test_mse

    def _vali(self, model, vali_loader, criterion):
        model.eval()
        total_loss = []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).to(self.device)
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())
        return np.average(total_loss)

    def _test(self, model, test_loader, criterion):
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).to(self.device)
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())

        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        mse, mae = metric(preds, trues)
        return mse, mae