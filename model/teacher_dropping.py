import random
from typing import List, Dict

import torch


class TeacherDropping:
    drop_methods = ["none", "lowest_loss", "layer_group"]

    def __init__(self, method="lowest_loss", p=0.5, student_layer_config=None):
        assert method in self.drop_methods, "Unknown method: {}".format(method)
        assert p == 0 or method in ["lowest_loss", "layer_group"]
        self.method = method
        self.p = p
        # {teacher_target_key: student_layer_index} — used by layer_group method
        self.student_layer_config = student_layer_config or {}

    def __call__(self, loss_dict: Dict[str, torch.Tensor], dset_name: List[str]):
        """
        Given a dictionary of losses,
        where keys are teacher names, and values are vectors of shape (B,) after token reduction
        this function aggregates the losses into a single loss tensor.

        Args:
            loss: (Dict[str, torch.Tensor]
                Loss incurred on each image from each teacher.
            dset_name: (List[str], of shape [B])
                Dataset name for each image
        """
        teachers = sorted(loss_dict.keys())

        loss_tensor = torch.stack([loss_dict[key] for key in teachers])
        B = loss_dict[teachers[0]].shape[0]
        assert loss_tensor.shape == (len(loss_dict), B)
        assert len(dset_name) == B

        if self.method == "none":
            # no drop, all teachers contribute to the loss
            coeffs = torch.ones_like(loss_tensor)

        elif self.method == "lowest_loss":
            # drop teachers with lowest loss,
            # i.e., teacher drop as in UNIC
            coeffs = torch.stack(
                [
                    _get_teacher_coefficients_by_loss(
                        loss_tensor[:, lix], drop_prob=self.p
                    )
                    for lix in range(loss_tensor.shape[1])
                ]
            ).t()

        elif self.method == "layer_group":
            # Apply lowest_loss dropping independently within each student-layer group.
            # Teachers mapping to the same student block compete only with each other,
            # so depth-ratio structure is respected: each block has its own drop decision.
            # Teachers absent from student_layer_config default to the final layer (key=None).
            layer_to_indices = {}
            for ti, tname in enumerate(teachers):
                s_layer = self.student_layer_config.get(tname, None)
                layer_to_indices.setdefault(s_layer, []).append(ti)

            coeffs = torch.zeros_like(loss_tensor)
            for group_indices in layer_to_indices.values():
                group_loss = loss_tensor[group_indices]  # (n_group, B)
                group_coeffs = torch.stack(
                    [
                        _get_teacher_coefficients_by_loss(
                            group_loss[:, lix], drop_prob=self.p
                        )
                        for lix in range(B)
                    ]
                ).t()  # (n_group, B)
                for i, ti in enumerate(group_indices):
                    coeffs[ti] = group_coeffs[i]

        else:
            raise NotImplementedError(
                "{}(method={}) is not implemented".format(
                    self.__class__.__name__, self.method
                )
            )

        assert coeffs.shape == loss_tensor.shape

        # make sure each image is assigned to at least one teacher
        assert torch.all(
            coeffs.sum(dim=0) >= 1
        ), "{} images in the batch are not assigned to any of the teachers".format(
            (coeffs.sum(dim=0) == 0).int().sum()
        )

        #####
        # Give every retained (image, target) pair equal weight across the batch.
        coeffs.div_(coeffs.sum())
        loss = (coeffs.clone().detach() * loss_tensor).sum()

        # sum the coefficients for each teacher
        # for logging purposes
        coeff_dict = {key: coeff for key, coeff in zip(teachers, coeffs.sum(dim=1))}

        return loss, coeff_dict


@torch.no_grad()
def _get_teacher_coefficients_by_loss(losses, drop_prob=0.5):
    """
    Given a list of losses from all teachers, return a list for their loss coefficients.
    Initially, all coefficients are 1.
    Then we flip coefficients for teachers with lowest loss to zeros with a probability drop_prob.
    """
    if isinstance(losses, (list, tuple)):
        losses = torch.stack(losses)

    # make sure that losses are 1D
    assert len(losses.shape) == 1

    coeffs = torch.ones_like(losses, requires_grad=False)

    # find the teacher with the highest loss
    max_loss_idx = torch.argmax(losses)

    # go through other teachers and
    # flip their coefficients to zeros with a probability drop_prob
    for i in range(len(losses)):
        if i != max_loss_idx:
            p = random.random()
            if p < drop_prob:
                coeffs[i] = 0

    return coeffs
