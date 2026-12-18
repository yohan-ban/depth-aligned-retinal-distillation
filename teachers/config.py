import os
from pathlib import Path

from .fundus_teachers import RetCLIPFundusTeacher, URFoundFundusTeacher, RETFoundFundusTeacher


ROOT = Path(os.environ.get("TEACHER_DIR", "checkpoints")).expanduser()
TEACHER_CFG = {
    "retclip": {
        "loader": RetCLIPFundusTeacher,
        "ckpt_path": ROOT / "ret-clip.pt",
        "depth": 12,
        "num_features": 768,
        "patch_size": 16,
        "token_types": ["cls", "patch"],
    },
    "urfound_mm": {
        "loader": URFoundFundusTeacher,
        "ckpt_path": ROOT / "urfound_mm.pth",
        "depth": 12,
        "num_features": 768,
        "patch_size": 16,
        "token_types": ["cls", "patch"],
    },
    "retfound_meh": {
        "loader": RETFoundFundusTeacher,
        "ckpt_path": ROOT / "RETFound_dinov2_meh.pth",
        "depth": 24,
        "num_features": 1024,
        "patch_size": 14,
        "token_types": ["cls", "patch"],
    },
}
