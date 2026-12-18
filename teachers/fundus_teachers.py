"""Frozen teacher features. Extra keys end with _additional_<one-based layer>."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, List, Optional

from clip.model import VisionTransformer as CLIPVisionTransformer

# ImageNet/CLIP normalization constants
_IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IN_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_CLIP_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def _denorm_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = _IN_MEAN.to(x.device, x.dtype)
    std  = _IN_STD.to(x.device, x.dtype)
    return x * std + mean


def _norm_clip(x: torch.Tensor) -> torch.Tensor:
    mean = _CLIP_MEAN.to(x.device, x.dtype)
    std  = _CLIP_STD.to(x.device, x.dtype)
    return (x - mean) / std


# ═══════════════════════════════════════════════════════════════════════════
# RetCLIP with main + additional layer extraction
# ═══════════════════════════════════════════════════════════════════════════

class RetCLIPFundusTeacher(nn.Module):
    """RET-CLIP teacher with optional additional layer extraction."""

    patch_size: int = 16

    def __init__(self, ckpt_path: str, main_layer: int = 11, additional_layers: Optional[List[int]] = None):
        """
        Args:
            ckpt_path: path to RET-CLIP checkpoint
            main_layer: primary layer index (0-indexed, default 11 for final)
            additional_layers: list of secondary layer indices (0-indexed) for extra distillation paths
        """
        super().__init__()

        state = torch.load(ckpt_path, map_location="cpu")
        visual_state = {
            k[len("module.visual."):]: v
            for k, v in state.items()
            if k.startswith("module.visual.")
        }

        embed_dim  = visual_state["conv1.weight"].shape[0]
        patch_size = visual_state["conv1.weight"].shape[-1]
        n_pos      = visual_state["positional_embedding"].shape[0]
        image_size = int((n_pos - 1) ** 0.5) * patch_size
        output_dim = visual_state["proj"].shape[1]
        depth      = max(
            int(k.split(".")[2]) + 1
            for k in visual_state
            if k.startswith("transformer.resblocks.")
        )
        heads = embed_dim // 64

        self.vit = CLIPVisionTransformer(
            input_resolution=image_size,
            patch_size=patch_size,
            width=embed_dim,
            layers=depth,
            heads=heads,
            output_dim=output_dim,
        )
        self.vit.load_state_dict(visual_state, strict=False)
        self.embed_dim = embed_dim
        self.depth = depth
        self.main_layer = main_layer
        self.additional_layers = additional_layers or []

        self._intermediate_outputs = {}
        self._register_hooks()

        for p in self.parameters():
            p.requires_grad_(False)

    def _register_hooks(self):
        def make_hook(layer_idx):
            def hook(module, input, output):
                self._intermediate_outputs[layer_idx] = output.detach()
            return hook

        for layer_idx in self.additional_layers:
            self.vit.transformer.resblocks[layer_idx].register_forward_hook(make_hook(layer_idx))

    @torch.no_grad()
    def forward_features(self, x: torch.Tensor) -> dict:
        x = _denorm_imagenet(x)
        x = _norm_clip(x)

        B = x.shape[0]
        v = self.vit

        x = v.conv1(x)
        x = x.reshape(B, self.embed_dim, -1).permute(0, 2, 1)

        cls = v.class_embedding.to(x.dtype) + \
              torch.zeros(B, 1, self.embed_dim, dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)

        pos_embed = v.positional_embedding.to(x.dtype)
        n_patches = x.shape[1] - 1
        n_train = pos_embed.shape[0] - 1
        if n_patches != n_train:
            cls_pos   = pos_embed[:1]
            patch_pos = pos_embed[1:]
            h = w = int(n_train ** 0.5)
            h_new = w_new = int(n_patches ** 0.5)
            patch_pos = patch_pos.reshape(1, h, w, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos.float(), size=(h_new, w_new), mode="bicubic", align_corners=False
            ).to(x.dtype).permute(0, 2, 3, 1).reshape(1, n_patches, -1).squeeze(0)
            pos_embed = torch.cat([cls_pos, patch_pos], dim=0)

        x = x + pos_embed
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)

        self._intermediate_outputs = {}
        x = v.transformer(x)
        x = x.permute(1, 0, 2)
        x = v.ln_post(x)

        result = {
            "x_norm_clstoken":    x[:, 0, :],
            "x_norm_patchtokens": x[:, 1:, :],
        }

        for layer_idx in self.additional_layers:
            if layer_idx in self._intermediate_outputs:
                out = self._intermediate_outputs[layer_idx].permute(1, 0, 2)  # (N,B,D)->(B,N,D)
                suffix = f"_additional_{layer_idx + 1}"  # 1-indexed in key name
                result[f"x_norm_clstoken{suffix}"]    = out[:, 0, :]
                result[f"x_norm_patchtokens{suffix}"] = out[:, 1:, :]

        return result


# ═══════════════════════════════════════════════════════════════════════════
# URFound-MM with main + additional layer extraction
# ═══════════════════════════════════════════════════════════════════════════

class URFoundFundusTeacher(nn.Module):
    """URFound-MM teacher with optional additional layer extraction."""

    patch_size: int = 16

    def __init__(self, ckpt_path: str, main_layer: int = 11, additional_layers: Optional[List[int]] = None):
        """
        Args:
            ckpt_path: path to URFound checkpoint
            main_layer: primary layer index (0-indexed, default 11 for final)
            additional_layers: list of secondary layer indices (0-indexed)
        """
        super().__init__()

        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0,
            dynamic_img_size=True,
        )

        full_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = full_state["model"]

        _ENCODER_PREFIXES = ("cls_token", "pos_embed", "patch_embed.", "blocks.", "norm.")
        encoder_state = {k: v for k, v in state.items()
                         if any(k.startswith(p) for p in _ENCODER_PREFIXES)}

        missing, unexpected = self.backbone.load_state_dict(encoder_state, strict=False)
        enc_missing = [k for k in missing
                       if not any(k.startswith(p) for p in ("head", "fc_norm", "pre_logits"))]
        if enc_missing:
            print(f"[URFoundFundusTeacher] missing: {enc_missing[:5]}")

        self.main_layer = main_layer
        self.additional_layers = additional_layers or []
        self._intermediate_outputs = {}

        self._register_hooks()

        for p in self.parameters():
            p.requires_grad_(False)

    def _register_hooks(self):
        def make_hook(layer_idx):
            def hook(module, input, output):
                self._intermediate_outputs[layer_idx] = output.detach()
            return hook

        for layer_idx in self.additional_layers:
            self.backbone.blocks[layer_idx].register_forward_hook(make_hook(layer_idx))

    @torch.no_grad()
    def forward_features(self, x: torch.Tensor) -> dict:
        self._intermediate_outputs = {}

        tokens = self.backbone.forward_features(x)  # (B, 197, 768)

        result = {
            "x_norm_clstoken":    tokens[:, 0, :],
            "x_norm_patchtokens": tokens[:, 1:, :],
        }

        for layer_idx in self.additional_layers:
            if layer_idx in self._intermediate_outputs:
                out = self._intermediate_outputs[layer_idx]
                suffix = f"_additional_{layer_idx + 1}"  # 1-indexed in key name
                result[f"x_norm_clstoken{suffix}"]    = out[:, 0, :]
                result[f"x_norm_patchtokens{suffix}"] = out[:, 1:, :]

        return result


# ═══════════════════════════════════════════════════════════════════════════
# RETFound-meh (DINOv2) with main + additional layer extraction
# ═══════════════════════════════════════════════════════════════════════════

class RETFoundFundusTeacher(nn.Module):
    """RETFound-DINOv2 teacher with optional additional layer extraction."""

    patch_size: int = 14

    def __init__(self, ckpt_path: str, main_layer: int = 23, additional_layers: Optional[List[int]] = None):
        """
        Args:
            ckpt_path: path to RETFound checkpoint
            main_layer: primary layer index (0-indexed, default 23 for final in 24-layer model)
            additional_layers: list of secondary layer indices (0-indexed)
        """
        super().__init__()

        state = torch.load(ckpt_path, map_location="cpu")["teacher"]
        new_state = {
            k[len("backbone."):]: v
            for k, v in state.items()
            if k.startswith("backbone.")
        }

        ckpt_pos_embed = new_state.get("pos_embed")
        if ckpt_pos_embed is not None:
            n_patches = ckpt_pos_embed.shape[1] - 1
            native_size = int(n_patches ** 0.5) * self.patch_size
        else:
            native_size = 518

        self.backbone = timm.create_model(
            "vit_large_patch14_dinov2",
            pretrained=False,
            img_size=native_size,
            num_classes=0,
            dynamic_img_size=True,
        )

        missing, unexpected = self.backbone.load_state_dict(new_state, strict=False)
        if missing:
            print(f"[RETFoundFundusTeacher] missing: {missing[:5]}")

        self.main_layer = main_layer
        self.additional_layers = additional_layers or []
        self._intermediate_outputs = {}

        self._register_hooks()

        for p in self.parameters():
            p.requires_grad_(False)

    def _register_hooks(self):
        def make_hook(layer_idx):
            def hook(module, input, output):
                self._intermediate_outputs[layer_idx] = output.detach()
            return hook

        for layer_idx in self.additional_layers:
            self.backbone.blocks[layer_idx].register_forward_hook(make_hook(layer_idx))

    @torch.no_grad()
    def forward_features(self, x: torch.Tensor) -> dict:
        self._intermediate_outputs = {}

        tokens = self.backbone.forward_features(x)  # (B, 1+N, 1024)

        result = {
            "x_norm_clstoken":    tokens[:, 0, :],
            "x_norm_patchtokens": tokens[:, 1:, :],
        }

        for layer_idx in self.additional_layers:
            if layer_idx in self._intermediate_outputs:
                out = self._intermediate_outputs[layer_idx]
                suffix = f"_additional_{layer_idx + 1}"  # 1-indexed in key name
                result[f"x_norm_clstoken{suffix}"]    = out[:, 0, :]
                result[f"x_norm_patchtokens{suffix}"] = out[:, 1:, :]

        return result
