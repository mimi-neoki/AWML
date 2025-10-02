from __future__ import annotations

import torch
from mmdet.models.task_modules.assigners import SimOTAAssigner
from mmdet.registry import TASK_UTILS
from mmdet3d.registry import TASK_UTILS as TASK_UTILS_3D


@TASK_UTILS.register_module(force=True)
@TASK_UTILS_3D.register_module(force=True)
class SimOTAAssignerCompat(SimOTAAssigner):
    """SimOTAAssigner wrapper that adapts PyTorch>=2.1 topk signature."""

    def dynamic_k_matching(self, cost: torch.Tensor, pairwise_ious: torch.Tensor,
                           num_gt: int, valid_mask: torch.Tensor):
        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)
        candidate_topk = min(self.candidate_topk, pairwise_ious.size(0))
        topk_ious, _ = torch.topk(pairwise_ious, candidate_topk, dim=0)
        dynamic_ks = torch.clamp(topk_ious.sum(0).int(), min=1)
        for gt_idx in range(num_gt):
            k = int(dynamic_ks[gt_idx].item())
            k = max(1, min(k, cost.size(0)))
            _, pos_idx = torch.topk(cost[:, gt_idx], k=k, largest=False)
            matching_matrix[:, gt_idx][pos_idx] = 1

        del topk_ious, dynamic_ks, pos_idx

        prior_match_gt_mask = matching_matrix.sum(1) > 1
        if prior_match_gt_mask.sum() > 0:
            cost_min, cost_argmin = torch.min(cost[prior_match_gt_mask, :], dim=1)
            matching_matrix[prior_match_gt_mask, :] *= 0
            matching_matrix[prior_match_gt_mask, cost_argmin] = 1
        fg_mask_inboxes = matching_matrix.sum(1) > 0
        valid_mask[valid_mask.clone()] = fg_mask_inboxes

        matched_gt_inds = matching_matrix[fg_mask_inboxes, :].argmax(1)
        matched_pred_ious = (matching_matrix * pairwise_ious).sum(1)[fg_mask_inboxes]
        return matched_pred_ious, matched_gt_inds
