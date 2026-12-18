import os
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import asdict

import torch
import torch.nn as nn

from teachers.forward import get_teacher_outputs

from .options import EncoderOptions, ProjectorOptions
from .encoder import vision_transformer
from .projector.tp import TransformerProjector
from .teacher_norm import TeacherNorm
from .teacher_dropping import TeacherDropping
from .losses import unic_loss
from .model_utils import extra_repr


logger = logging.getLogger(__name__)


class DUNE(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        projectors: nn.ModuleDict,
        teacher_norms: nn.ModuleDict,
        apply_last_enc_norm: bool = False,
        student_layer_config: Optional[Dict[str, int]] = None,
    ):
        """
        Args:
            student_layer_config: dict mapping teacher-target key → student layer index (1-indexed).
                e.g. {"retclip_additional_7": 7, "retfound_meh_additional_17": 9}
                Keys absent from this dict use the final encoder output.
        """
        super().__init__()
        self.encoder = encoder
        self.projectors = projectors
        self.teacher_norms = teacher_norms
        self.apply_last_enc_norm = apply_last_enc_norm
        self.student_layer_config = student_layer_config or {}

        # Build flat list of individual blocks (encoder uses BlockChunk grouping)
        _all_blocks = []
        for chunk in self.encoder.blocks:
            for blk in chunk:
                _all_blocks.append(blk)
        self._all_blocks = _all_blocks
        n_blocks = len(_all_blocks)
        self._n_blocks = n_blocks

        self._student_intermediates: Dict[int, torch.Tensor] = {}
        self._hooks = []

        # Layers equal to n_blocks (final) fall back to encoder output — no hook needed
        hooked_layers = {
            s_layer
            for s_layer in self.student_layer_config.values()
            if s_layer is not None and s_layer != n_blocks
        }

        for layer_idx in hooked_layers:
            assert 1 <= layer_idx < n_blocks, (
                f"student_layer_config: layer {layer_idx} out of range "
                f"[1, {n_blocks}] for a {n_blocks}-block encoder. "
                f"Use {n_blocks} to map to the final encoder output."
            )

            def _make_hook(idx: int):
                def _hook(module, input, output):
                    # ViT block output: (B, N, D) — N = 1 (cls) + num_patches + num_register_tokens
                    self._student_intermediates[idx] = output
                return _hook

            h = _all_blocks[layer_idx - 1].register_forward_hook(_make_hook(layer_idx))
            self._hooks.append(h)

        if hooked_layers:
            logger.info(
                "[StudentLayerDistillation] Hooked student blocks: %s  "
                "(final block %d uses encoder output directly)",
                sorted(hooked_layers), n_blocks,
            )

    def extra_repr(self) -> str:
        return extra_repr(self)

    @property
    def patch_size(self) -> int:
        return self.encoder.patch_size  # type: ignore

    def _get_student_src(self, tname: str, enc_out: torch.Tensor) -> torch.Tensor:
        """Return the student feature tensor for a given teacher-target key."""
        s_layer = self.student_layer_config.get(tname, None)
        if s_layer is None or s_layer == self._n_blocks:
            # Default: use final encoder output (cls + patch, register tokens already stripped)
            return enc_out

        # Intermediate block output: (B, 1 + n_reg + N_patch, D)
        raw = self._student_intermediates[s_layer]

        # Strip register tokens so shape matches enc_out: (B, 1 + N_patch, D)
        # DINOv2 token order: [cls, reg_1, ..., reg_k, patch_1, ..., patch_N]
        n_reg = getattr(self.encoder, 'num_register_tokens', 0)
        if n_reg > 0:
            raw = torch.cat([raw[:, :1], raw[:, 1 + n_reg:]], dim=1)

        return raw

    def get_encoder_output(
        self, image: torch.Tensor, concat_cls_patch=True
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        out_dict = self.encoder(image, apply_norm=self.apply_last_enc_norm)

        enc_out = out_dict
        if concat_cls_patch:
            enc_out = torch.cat(
                [
                    out_dict["x_norm_clstoken"].unsqueeze(1),
                    out_dict["x_norm_patchtokens"],
                ],
                dim=1,
            )

        return enc_out

    def get_projector_output(
        self,
        image: torch.Tensor,
        teacher: str = "retclip",
        reshape_patch_tokens: bool = True,
        return_cls_token: bool = True,
        return_as_list: bool = False,
    ):
        self._student_intermediates.clear()
        enc_out = self.get_encoder_output(image)
        src = self._get_student_src(teacher, enc_out)

        proj_out = {
            "cls": (pout := self.projectors[teacher](src))[:, 0],
            "patch": pout[:, 1:],
        }

        cls_token = proj_out["cls"]
        patch_tokens = proj_out["patch"]

        if reshape_patch_tokens:
            B, _, w, h = image.shape
            patch_tokens = (
                patch_tokens.reshape(B, w // self.patch_size, h // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
            )

        if return_cls_token and return_as_list:
            return [cls_token, patch_tokens]
        elif return_cls_token:
            return cls_token, patch_tokens
        elif return_as_list:
            return [patch_tokens]
        else:
            return patch_tokens

    def forward(
        self,
        image: torch.Tensor,
        dset_name: List[str],
        teachers: Dict[str, nn.Module],
        tdrop: TeacherDropping,
        tnorms_ema_mom: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Clear intermediate cache from previous forward pass
        self._student_intermediates.clear()

        # Single encoder forward — hooks populate _student_intermediates
        enc_out = self.get_encoder_output(image)

        # Each projector pulls from its designated student layer
        proj_out = {
            tname: {"cls": (pout := proj(self._get_student_src(tname, enc_out)))[:, 0],
                    "patch": pout[:, 1:]}
            for tname, proj in self.projectors.items()
        }

        teacher_out = get_teacher_outputs(
            image,
            teachers,
            self.patch_size,
            self.teacher_norms,
            tnorms_ema_mom if self.training else 0.0,
        )

        loss, loss_dict = unic_loss(
            proj_out,
            teacher_out,
            dset_name,
            tdrop,
        )

        return loss, loss_dict


def build_encoder(image_size: int, extra_args: Dict) -> nn.Module:
    args = asdict(EncoderOptions())
    args.update(extra_args)
    args["image_size"] = image_size
    return vision_transformer.get_model(**args)


def build_projector(input_dim: int, output_dim: int, extra_args: Dict) -> nn.Module:
    args = asdict(ProjectorOptions(input_dim, output_dim))
    args.update(extra_args)
    return TransformerProjector(**args)


def load_student_encoder_from_checkpoint(ckpt_fname, ckpt_key="model"):
    assert os.path.isfile(ckpt_fname), "Student checkpoint ({}) not found!".format(
        ckpt_fname
    )
    ckpt = torch.load(ckpt_fname, "cpu", weights_only=False)

    encoder = build_encoder(ckpt["args"].image_size, ckpt["args"].enc_args)

    state_dict = ckpt.get(ckpt_key, ckpt)
    encoder.load_state_dict(
        {
            k.replace("module.", "")
            .replace("_orig_mod.", "")
            .replace("encoder.", ""): v
            for k, v in state_dict.items()
            if "encoder." in k
        }
    )

    iter = ckpt.get("iter", 0)
    logger.info(
        "Loaded student encoder from checkpoint {} trained for {} iterations".format(
            ckpt_fname, iter
        )
    )

    return encoder, iter


def build_student_from_args(args):
    from teachers import TEACHER_CFG

    encoder = build_encoder(args.image_size, args.enc_args)
    if not hasattr(args.enc_args, "num_heads"):
        args.proj_args["num_heads"] = encoder.num_heads

    layer_config = getattr(args, "layer_config", {})
    student_layer_config = getattr(args, "student_layer_config", {})

    projectors = {}
    teacher_norms = {}

    for tname in args.teachers:
        proj_indim: int = encoder.embed_dim
        proj_outdim: int = TEACHER_CFG[tname]["num_features"]
        token_types = TEACHER_CFG[tname]["token_types"]

        projectors[tname] = build_projector(proj_indim, proj_outdim, args.proj_args)
        teacher_norms[tname] = TeacherNorm(token_types, proj_outdim)

        cfg = layer_config.get(tname, {})
        for layer_1idx in cfg.get("additional_teachers", []):
            add_tname = "{}_additional_{}".format(tname, layer_1idx)
            projectors[add_tname] = build_projector(proj_indim, proj_outdim, args.proj_args)
            teacher_norms[add_tname] = TeacherNorm(token_types, proj_outdim)

    projectors = nn.ModuleDict(projectors)
    teacher_norms = nn.ModuleDict(teacher_norms)

    dune_args = getattr(args, "dune_args", {})
    model = DUNE(
        encoder,
        projectors,
        teacher_norms,
        apply_last_enc_norm=dune_args.get("last_enc_norm", False),
        student_layer_config=student_layer_config,
    )

    # Log student layer mapping
    if student_layer_config:
        logger.info("[StudentLayerDistillation] Mapping: %s", student_layer_config)
    else:
        logger.info("[StudentLayerDistillation] All projectors use final encoder output (v1 behavior)")

    return model


def load_student_from_checkpoint(ckpt_fname, ckpt_key="model"):
    assert os.path.isfile(ckpt_fname), ckpt_fname
    ckpt = torch.load(ckpt_fname, "cpu", weights_only=False)

    model = build_student_from_args(ckpt["args"])

    state_dict = ckpt.get(ckpt_key, ckpt)
    state_dict = {
        k.replace("module.", "").replace("_orig_mod.", ""): v
        for k, v in state_dict.items()
    }
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        raise RuntimeError(
            "state_dict mismatch loading '{}'. Original error: {}".format(ckpt_fname, e)
        ) from e

    iter = ckpt.get("iter", 0)
    logger.info(
        "Loaded student from checkpoint {} trained for {} iterations".format(
            ckpt_fname, iter
        )
    )

    return model, iter


def load_dune_encoder_from_checkpoint(*args, **kwargs):
    return load_student_encoder_from_checkpoint(*args, **kwargs)


def load_dune_from_checkpoint(*args, **kwargs):
    return load_student_from_checkpoint(*args, **kwargs)
