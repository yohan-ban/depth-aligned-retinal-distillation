"""Paper experiments. Inspect an experiment with just the Python standard library."""
import argparse
import json


# (number of targets, depth alignment, loss aggregation, nominal learning rate)
RECIPES = {
    "joint": (10, True, "none", 0.002),
    "unaligned": (10, False, "none", 0.002),
    "global-drop": (10, True, "lowest_loss", 0.002),
    "grouped-drop": (10, True, "layer_group", 0.002),
    "final-only": (3, False, "lowest_loss", 0.003),
    "six-final": (6, False, "lowest_loss", 0.003),
    "ten-final": (10, False, "lowest_loss", 0.003),
}

LAYERS = {
    "retclip": (12, [7, 9, 10]),
    "retfound_meh": (24, [17, 19, 21]),
    "urfound_mm": (12, [11]),
}


def aligned_block(layer, depth, student_depth=12):
    # Equation 2. Resolve half-block ties toward the deeper block.
    return (2 * student_depth * layer + depth) // (2 * depth)


def get_recipe(name):
    count, align, method, lr = RECIPES[name]
    teachers, student = {}, {}
    for teacher, (depth, layers) in LAYERS.items():
        extra = layers[:{3: 0, 6: 1, 10: len(layers)}[count]]
        teachers[teacher] = {"main": depth, "additional_teachers": extra}
        if align:
            student[teacher] = 12
            for layer in extra:
                student[f"{teacher}_additional_{layer}"] = aligned_block(layer, depth)
    return {
        "teacher_layer_config": teachers,
        "student_layer_config": student,
        "tdrop_args": {"method": method, "p": 0 if method == "none" else 0.5},
        "lr": lr,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES, nargs="?", default="joint")
    print(json.dumps(get_recipe(parser.parse_args().recipe), indent=2))
