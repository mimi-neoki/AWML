import torch
from mmdet.models.task_modules import MATCH_COSTS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps, bbox_xyxy_to_cxcywh
from mmdet3d.registry import TASK_UTILS as MMDET3D_TASK_UTILS


def register_match_cost(name=None):
    """Register match cost to both 2D and 3D task util registries."""

    def decorator(cls):
        MATCH_COSTS.register_module(force=True, name=name)(cls)
        MMDET3D_TASK_UTILS.register_module(force=True, name=name or cls.__name__)(cls)
        return cls

    return decorator


@register_match_cost()
class BBox3DL1CostAssigner:
    def __init__(self, weight=1.0):
        self.weight = weight

    def __call__(self, bbox_pred, gt_bboxes):
        bbox_cost = torch.cdist(bbox_pred.float(), gt_bboxes.float(), p=1)
        return bbox_cost * self.weight


@register_match_cost()
class BBoxL1CostAssigner:
    def __init__(self, weight=1.0, box_format="xyxy"):
        assert box_format in ["xyxy", "xywh"]
        self.weight = weight
        self.box_format = box_format

    def __call__(self, bbox_pred, gt_bboxes):
        if self.box_format == "xywh":
            gt_bboxes = bbox_xyxy_to_cxcywh(gt_bboxes)
        elif self.box_format == "xyxy":
            bbox_pred = bbox_cxcywh_to_xyxy(bbox_pred)
        bbox_cost = torch.cdist(bbox_pred.float(), gt_bboxes.float(), p=1)
        return bbox_cost * self.weight


@register_match_cost()
class FocalLossCostAssigner:
    def __init__(self, weight=1.0, alpha=0.25, gamma=2, eps=1e-12, binary_input=False):
        self.weight = weight
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.binary_input = binary_input

    def _focal_loss_cost(self, cls_pred, gt_labels):
        cls_pred = cls_pred.sigmoid()
        neg_cost = -(1 - cls_pred + self.eps).log() * (1 - self.alpha) * cls_pred.pow(self.gamma)
        pos_cost = -(cls_pred + self.eps).log() * self.alpha * (1 - cls_pred).pow(self.gamma)
        cls_cost = pos_cost[:, gt_labels] - neg_cost[:, gt_labels]
        return cls_cost * self.weight

    def _mask_focal_loss_cost(self, cls_pred, gt_labels):
        cls_pred = cls_pred.flatten(1)
        gt_labels = gt_labels.flatten(1).float()
        n = cls_pred.shape[1]
        cls_pred = cls_pred.sigmoid()
        neg_cost = -(1 - cls_pred + self.eps).log() * (1 - self.alpha) * cls_pred.pow(self.gamma)
        pos_cost = -(cls_pred + self.eps).log() * self.alpha * (1 - cls_pred).pow(self.gamma)
        cls_cost = torch.einsum("nc,mc->nm", pos_cost, gt_labels) + torch.einsum("nc,mc->nm", neg_cost, (1 - gt_labels))
        return cls_cost / n * self.weight

    def __call__(self, cls_pred, gt_labels):
        if self.binary_input:
            return self._mask_focal_loss_cost(cls_pred, gt_labels)
        return self._focal_loss_cost(cls_pred, gt_labels)


@register_match_cost()
class IoUCostAssigner:
    def __init__(self, iou_mode="giou", weight=1.0):
        self.weight = weight
        self.iou_mode = iou_mode

    def __call__(self, bboxes, gt_bboxes):
        overlaps = bbox_overlaps(bboxes, gt_bboxes, mode=self.iou_mode, is_aligned=False)
        iou_cost = -overlaps
        return iou_cost * self.weight
