"""Convert one-based layer numbers to zero-based indices for the teacher wrappers."""

from .config import TEACHER_CFG


def build_teachers(teacher_names, layer_config=None, device="cuda"):
    teachers = {}
    for name in teacher_names:
        spec = TEACHER_CFG[name]
        path = spec["ckpt_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint at {path}. Set TEACHER_DIR.")
        layers = (layer_config or {}).get(name, {})
        depth = spec["depth"]
        extra = layers.get("additional_teachers", [])
        if layers.get("main", depth) != depth:
            raise ValueError(f"{name} main layer must be the final layer ({depth})")
        if len(set(extra)) != len(extra) or any(not 1 <= i < depth for i in extra):
            raise ValueError(f"Invalid intermediate layers for {name}: {extra}")
        teacher = spec["loader"](str(path), main_layer=depth - 1,
                                 additional_layers=[i - 1 for i in extra])
        teachers[name] = teacher.to(device).eval().requires_grad_(False)
    return teachers
