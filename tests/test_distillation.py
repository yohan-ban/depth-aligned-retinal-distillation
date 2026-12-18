"""Small CPU checks with synthetic inputs and no external checkpoints."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from data.fundus import FundusCSVDataset
from model.dune import build_student_from_args
from model.teacher_dropping import TeacherDropping
from recipes import RECIPES, get_recipe


class DistillationTests(unittest.TestCase):
    def test_paper_mapping(self):
        joint = get_recipe("joint")
        self.assertEqual(joint["student_layer_config"], {
            "retclip": 12, "retclip_additional_7": 7,
            "retclip_additional_9": 9, "retclip_additional_10": 10,
            "retfound_meh": 12, "retfound_meh_additional_17": 9,
            "retfound_meh_additional_19": 10, "retfound_meh_additional_21": 11,
            "urfound_mm": 12, "urfound_mm_additional_11": 11,
        })
        self.assertEqual(get_recipe("unaligned"), dict(joint, student_layer_config={}))
        for name, (count, aligned, method, lr) in RECIPES.items():
            recipe = get_recipe(name)
            layers = recipe["teacher_layer_config"]
            self.assertEqual(sum(1 + len(t["additional_teachers"]) for t in layers.values()), count)
            self.assertEqual(len(recipe["student_layer_config"]), count if aligned else 0)

    def test_loss_aggregation(self):
        losses = {"a": torch.tensor([1., 3.]), "b": torch.tensor([2., 1.]),
                  "c": torch.tensor([4., 2.])}
        # At p=1 only the hardest target in each group survives.
        groups = {"a": 9, "b": 9, "c": 12}
        for method, p, expected in [("none", 0, 13/6), ("lowest_loss", 1, 3.5),
                                    ("layer_group", 1, 11/4)]:
            loss, coeff = TeacherDropping(method, p, groups)(losses, ["fundus"] * 2)
            self.assertAlmostEqual(loss.item(), expected, places=5)
            self.assertAlmostEqual(sum(coeff.values()).item(), 1., places=5)

    def test_one_pass_and_gradients(self):
        recipe = get_recipe("joint")
        layers = recipe["teacher_layer_config"]
        args = SimpleNamespace(image_size=28, enc_args={"arch": "vit_tiny"}, proj_args={},
                               teachers=list(layers), layer_config=layers,
                               student_layer_config=recipe["student_layer_config"])
        model = build_student_from_args(args)
        calls = []
        model.encoder.register_forward_hook(lambda *_: calls.append(1))
        targets = {}
        for name, proj in model.projectors.items():
            targets[name] = {"cls": torch.randn(2, proj.output_dim),
                             "patch": torch.randn(2, 4, proj.output_dim)}
        with patch("model.dune.get_teacher_outputs", return_value=targets):
            loss, metrics = model(torch.randn(2, 3, 28, 28), ["fundus"] * 2, {},
                                  TeacherDropping(**recipe["tdrop_args"]))
        self.assertEqual(calls, [1])
        self.assertEqual(set(model._student_intermediates), {7, 9, 10, 11})
        self.assertEqual(len(targets), 10)
        loss.backward()
        for name, proj in model.projectors.items():
            self.assertAlmostEqual(metrics["t_coeff_" + name].item(), 0.1)
            self.assertGreater(proj.linear.weight.grad.norm().item(), 0.)
        self.assertGreater(model.encoder.patch_embed.proj.weight.grad.norm().item(), 0.)

    def test_csv_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "images.csv"
            manifest.write_text("image_path\na.png\nb.png\nc.png\n")
            Image.new("RGB", (8, 8)).save(Path(tmp) / "a.png")
            train = FundusCSVDataset(manifest, "train", n_val=1)
            val = FundusCSVDataset(manifest, "val", n_val=1)
            self.assertEqual(train.samples, ["a.png", "b.png"])
            self.assertEqual(val.samples, ["c.png"])
            self.assertEqual(train[0][0].size, (8, 8))
            with self.assertRaises(ValueError):
                FundusCSVDataset(manifest, "train", n_val=3)


if __name__ == "__main__":
    unittest.main()
