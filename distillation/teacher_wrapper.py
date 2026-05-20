import torch
import torch.nn as nn

class TeacherWrapper(nn.Module):
    """
    Wraps a PatchTST teacher model to capture intermediate representations
    for knowledge distillation, WITHOUT modifying TSLib source code.

    Uses PyTorch forward hooks to extract:
    - patch_embed: output of the patch embedding layer
    - attn_map: attention weights from the encoder layers
    """

    def __init__(self, teacher_model):
        super().__init__()
        self.model = teacher_model
        self._patch_embed = None
        self._attn_maps = []

        # Register hook on patch_embedding layer
        def patch_hook(module, input, output):
            # output is (enc_out, n_vars)
            # enc_out: [bs*nvars, patch_num, d_model]
            self._patch_embed = output[0].detach()

        self.model.patch_embedding.register_forward_hook(patch_hook)

        # Register hook on each encoder layer to capture attention
        def attn_hook(module, input, output):
            # output is (enc_out, attn)
            if len(output) == 2 and output[1] is not None:
                # attn: [B, H, N, N]
                # Average over heads -> [B, N, N]
                attn = output[1].mean(dim=1).detach()
                self._attn_maps.append(attn)

        # Enable output_attention and register hooks
        for layer in self.model.encoder.attn_layers:
            layer.attention.inner_attention.output_attention = True
            layer.register_forward_hook(attn_hook)

    def get_patch_embed(self):
        return self._patch_embed

    def get_attn_map(self, layer=-1):
        """
        Get attention map from a specific layer.
        layer=-1: last layer (default, layer 2 for 3-layer model)
        """
        if not self._attn_maps:
            return None
        return self._attn_maps[layer]

    def clear_hooks(self):
        self._patch_embed = None
        self._attn_maps = []

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        self.clear_hooks()
        return self.model(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
