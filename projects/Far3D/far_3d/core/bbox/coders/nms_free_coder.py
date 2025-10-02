import torch
from mmdet.models.task_modules import BBOX_CODERS, BaseBBoxCoder
from mmdet3d.registry import TASK_UTILS as MMDET3D_TASK_UTILS

from projects.Far3D.far_3d.core.bbox.util import denormalize_bbox


@BBOX_CODERS.register_module(force=True)
class NMSFreeCoder(BaseBBoxCoder):
    """Bbox coder for NMS-free detector."""

    def __init__(
        self,
        pc_range,
        voxel_size=None,
        post_center_range=None,
        max_num=100,
        score_threshold=None,
        num_classes=10,
    ):
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        raise NotImplementedError

    def decode_single(self, cls_scores, bbox_preds):
        max_num = self.max_num
        cls_scores = cls_scores.sigmoid()
        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes
        bbox_index = torch.div(indexs, self.num_classes, rounding_mode="floor")
        bbox_preds = bbox_preds[bbox_index]

        final_box_preds = denormalize_bbox(bbox_preds, self.pc_range)
        final_scores = scores
        final_labels = labels

        if self.score_threshold is not None:
            thresh_mask = final_scores >= self.score_threshold
        else:
            thresh_mask = torch.ones_like(final_scores, dtype=torch.bool)

        if self.post_center_range is not None:
            post_center_range = torch.tensor(self.post_center_range, device=scores.device)
            mask = (final_box_preds[..., :3] >= post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <= post_center_range[3:]).all(1)
            mask &= thresh_mask
            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            labels = final_labels[mask]
            return dict(bboxes=boxes3d, scores=scores, labels=labels)

        raise NotImplementedError("post_center_range must be provided for batch decode")

    def decode(self, preds_dicts):
        all_cls_scores = preds_dicts["all_cls_scores"][-1]
        all_bbox_preds = preds_dicts["all_bbox_preds"][-1]

        batch_size = all_cls_scores.size(0)
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(self.decode_single(all_cls_scores[i], all_bbox_preds[i]))
        return predictions_list


MMDET3D_TASK_UTILS.register_module(force=True, name="NMSFreeCoder")(NMSFreeCoder)
