import torch
import torch.nn as nn

class OnlineAdaptation:
    """
    Online adaptation for the student model.
    Fine-tunes the model on recent data when drift is detected.
    """

    def __init__(self, model, device, mode="last_layer", lr=1e-4, epochs=5):
        self.model = model.to(device)
        self.device = device
        self.mode = mode
        self.epochs = epochs
        self.mse = nn.MSELoss()

        # Configure which parameters to update
        if mode == "last_layer":
            params = []
            for name, param in model.named_parameters():
                if "head" in name or "projection" in name or "output" in name:
                    params.append(param)
                else:
                    param.requires_grad = False
            self.optimizer = torch.optim.AdamW(params, lr=lr)

        elif mode == "full":
            for p in model.parameters():
                p.requires_grad = True
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def adapt(self, recent_x, recent_y):
        """
        Fine-tune model on recent data.
        Args:
            recent_x: [B, L, D] input
            recent_y: [B, H, D] target
        Returns:
            loss_history: list of loss values
        """
        self.model.train()
        losses = []

        x = recent_x.float().to(self.device)
        y = recent_y.float().to(self.device)

        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = self.mse(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(loss.item())

        return losses
