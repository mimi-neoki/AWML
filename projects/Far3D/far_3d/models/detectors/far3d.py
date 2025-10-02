# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
#  Modified by Shihao Wang
# ------------------------------------------------------------------------
from __future__ import annotations

from typing import Dict, List
from numbers import Number

import torch
from mmengine.runner.amp import autocast
from mmengine.structures import InstanceData
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from mmdet3d.structures.ops.transforms import bbox3d2result

from projects.Far3D.far_3d.models.utils.grid_mask import GridMask
from projects.Far3D.far_3d.models.utils.misc import locations


@MODELS.register_module()
class Far3D(MVXTwoStageDetector):
    """Far3D detector implemented on MMEngine/MMDet3D stack."""

    INPUT_TENSORS = [
        "lidar2img",
        "intrinsics",
        "extrinsics",
        "timestamp",
        "img_timestamp",
        "ego_pose",
        "ego_pose_inv",
        "img",
        "img_feats",
        "prev_exists",
    ]

    def __init__(
        self,
        use_grid_mask: bool = False,
        pts_voxel_encoder=None,
        pts_middle_encoder=None,
        pts_fusion_layer=None,
        img_backbone=None,
        pts_backbone=None,
        img_neck=None,
        pts_neck=None,
        pts_bbox_head=None,
        img_roi_head=None,
        img_rpn_head=None,
        train_cfg=None,
        test_cfg=None,
        stride: List[int] | int = 16,
        position_level: List[int] | None = None,
        single_test: bool = False,
        depth_branch: Dict | None = None,
        **kwargs,
    ):
        super().__init__(
            pts_voxel_encoder=pts_voxel_encoder,
            pts_middle_encoder=pts_middle_encoder,
            pts_fusion_layer=pts_fusion_layer,
            img_backbone=img_backbone,
            pts_backbone=pts_backbone,
            img_neck=img_neck,
            pts_neck=pts_neck,
            pts_bbox_head=pts_bbox_head,
            img_roi_head=img_roi_head,
            img_rpn_head=img_rpn_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            **kwargs,
        )

        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.prev_scene_token = None
        self.single_test = single_test

        if isinstance(stride, int):
            self.stride = [stride]
        else:
            self.stride = list(stride)
        if position_level is None:
            self.position_level = list(range(len(self.stride)))
        else:
            self.position_level = list(position_level)

        if depth_branch is not None:
            self.depth_branch = MODELS.build(depth_branch)
        else:
            self.depth_branch = None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def stack_tensors(self, data: dict):
        for key, values in list(data.items()):
            if isinstance(values, list) and values and isinstance(values[0], torch.Tensor):
                data[key] = torch.stack(values, dim=0)

    def _select_latest_frame(self, value):
        if isinstance(value, torch.Tensor):
            if value.dim() >= 2:
                return value[:, -1]
            return value
        if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            return [v[-1] for v in value]
        return value

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def extract_img_feat(self, img: torch.Tensor, return_depth: bool = False):
        if img is None:
            return None, None if return_depth else None

        while img.dim() > 6 and img.size(0) == 1:
            img = img.squeeze(0)

        if img.dim() == 6:
            B, T, N, C, H, W = img.shape
            img = img.reshape(B * T * N, C, H, W)
            len_queue = T
            num_cams = N
        elif img.dim() == 5:
            B, N, C, H, W = img.shape
            img = img.reshape(B * N, C, H, W)
            len_queue = 1
            num_cams = N
        else:
            raise ValueError(f"Unsupported image shape {img.shape}")

        if self.use_grid_mask:
            img = self.grid_mask(img)

        img_feats = self.img_backbone(img)
        if isinstance(img_feats, dict):
            img_feats = list(img_feats.values())
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        B = img_feats[0].shape[0] // (len_queue * num_cams)
        feat_list = []
        for level in self.position_level:
            feat = img_feats[level]
            _, C_out, H_out, W_out = feat.shape
            feat = feat.view(B, len_queue, num_cams, C_out, H_out, W_out)
            feat = feat.reshape(B, len_queue * num_cams, C_out, H_out, W_out)
            feat_list.append(feat)

        depths = None
        if return_depth and self.depth_branch is not None:
            depths = self.depth_branch(feat_list)

        if return_depth:
            return feat_list, depths
        return feat_list

    def extract_feat(self, img, return_depth=False):
        img_feats, depths = self.extract_img_feat(img, return_depth=return_depth)
        if return_depth:
            return img_feats, depths
        return img_feats

    def prepare_location(self, img_metas, **data):
        if isinstance(img_metas, list):
            if isinstance(img_metas[0], list):
                pad_shape = img_metas[0]["pad_shape"]
            else:
                pad_shape = img_metas[0]["pad_shape"]
        elif isinstance(img_metas, dict):
            pad_shape = img_metas["pad_shape"]
        else:
            raise TypeError(f"Unsupported img_metas type: {type(img_metas)}")

        if isinstance(pad_shape, (list, tuple)) and pad_shape:
            if isinstance(pad_shape[0], (list, tuple)):
                pad_shape = pad_shape[0]

        if isinstance(pad_shape, Number):
            pad_shape = (pad_shape,)

        dims: List[float] = []
        if isinstance(pad_shape, (list, tuple)):
            queue = list(pad_shape)
            while queue and len(dims) < 2:
                item = queue.pop(0)
                if isinstance(item, (list, tuple)):
                    queue = list(item) + queue
                elif isinstance(item, Number):
                    dims.append(float(item))
                elif hasattr(item, "item"):
                    dims.append(float(item))
        pad_h, pad_w = (dims + [None, None])[:2]
        if (pad_h is None or pad_w is None) and "img" in data:
            img_tensor = data["img"]
            if isinstance(img_tensor, torch.Tensor) and img_tensor.dim() >= 4:
                pad_h = int(img_tensor.shape[-2])
                pad_w = int(img_tensor.shape[-1])

        if pad_h is None or pad_w is None:
            raise ValueError(
                f"img_metas must contain pad_shape with height and width, got {pad_shape!r}"
            )

        location_r = []
        for lvl, feat in enumerate(data["img_feats"]):
            bs, n = feat.shape[:2]
            x = feat.reshape(bs * n, *feat.shape[2:])
            stride = self.stride[lvl] if isinstance(self.stride, (list, tuple)) else self.stride
            location = locations(x, stride, pad_h, pad_w)[None].repeat(bs * n, 1, 1, 1)
            location_r.append(location)
        return location_r

    def forward_roi_head(self, location, **data):
        outs_roi = self.img_roi_head(location, **data)
        return outs_roi

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def forward_pts_train(
        self,
        gt_bboxes_3d,
        gt_labels_3d,
        gt_bboxes,
        gt_labels,
        img_metas,
        centers2d,
        depths,
        **data,
    ):
        location = self.prepare_location(img_metas, **data)
        outs_roi = self.forward_roi_head(location, **data)
        bbox_dict = self.img_roi_head.get_bboxes(outs_roi, **data)
        outs_roi.update(bbox_dict)
        outs = self.pts_bbox_head(img_metas, outs_roi, **data)
        cls_device = outs['all_cls_scores'].device if isinstance(outs, dict) else None

        def _unwrap_sequence(seq):
            result = []
            for item in seq:
                value = item
                while isinstance(value, (list, tuple)) and len(value) == 1:
                    value = value[0]
                result.append(value)
            return result

        if isinstance(gt_labels_3d, torch.Tensor):
            gt_labels_clean = [gt_labels_3d.to(cls_device) if cls_device else gt_labels_3d]
        elif isinstance(gt_labels_3d, (list, tuple)):
            unwrapped_labels = _unwrap_sequence(gt_labels_3d)
            gt_labels_clean = []
            for labels in unwrapped_labels:
                if isinstance(labels, torch.Tensor):
                    val = labels
                else:
                    val = torch.as_tensor(labels, dtype=torch.long, device=cls_device)
                if cls_device:
                    val = val.to(cls_device)
                gt_labels_clean.append(val.to(torch.long))
        else:
            raise TypeError(f"Unsupported gt_labels_3d type {type(gt_labels_3d)}")

        if isinstance(gt_bboxes_3d, (list, tuple)):
            unwrapped_bboxes_3d = []
            for boxes in gt_bboxes_3d:
                value = boxes
                while isinstance(value, (list, tuple)) and len(value) == 1:
                    value = value[0]
                unwrapped_bboxes_3d.append(value)
            gt_bboxes_clean = unwrapped_bboxes_3d
        else:
            gt_bboxes_clean = [gt_bboxes_3d]

        gt_bboxes = _unwrap_sequence(gt_bboxes) if gt_bboxes is not None else []
        gt_labels = _unwrap_sequence(gt_labels) if gt_labels is not None else []
        centers2d = _unwrap_sequence(centers2d) if centers2d is not None else []
        depths = _unwrap_sequence(depths) if depths is not None else []


        def _ensure_tensor_list(seq, dtype, device=None, empty_shape=None):
            def _strip_singleton(value):
                while isinstance(value, (list, tuple)) and len(value) == 1:
                    value = value[0]
                return value

            def _empty_tensor():
                shape = empty_shape if empty_shape is not None else (0,)
                tensor = torch.zeros(shape, dtype=dtype)
                if device is not None:
                    tensor = tensor.to(device)
                return tensor

            def _to_tensor(value):
                value = _strip_singleton(value)
                if isinstance(value, torch.Tensor):
                    tensor = value.to(dtype=dtype)
                    if device is not None:
                        tensor = tensor.to(device)
                    return tensor
                if isinstance(value, (list, tuple)):
                    if len(value) == 0:
                        return _empty_tensor()
                    if all(isinstance(v, torch.Tensor) for v in value):
                        tensor = value[-1].to(dtype=dtype)
                        if device is not None:
                            tensor = tensor.to(device)
                        return tensor
                    tensor = torch.as_tensor(value, dtype=dtype)
                    if device is not None:
                        tensor = tensor.to(device)
                    return tensor
                if value is None:
                    return _empty_tensor()
                tensor = torch.as_tensor(value, dtype=dtype)
                if device is not None:
                    tensor = tensor.to(device)
                return tensor

            result = []
            for item in seq:
                item = _strip_singleton(item)
                if isinstance(item, (list, tuple)):
                    result.append([_to_tensor(v) for v in item])
                else:
                    result.append(_to_tensor(item))
            return result

        label_device = cls_device or (gt_labels[0].device if gt_labels and isinstance(gt_labels[0], torch.Tensor) else None)
        gt_labels = _ensure_tensor_list(gt_labels, torch.long, label_device, empty_shape=(0,)) if gt_labels else []
        center_device = cls_device or (centers2d[0].device if centers2d and isinstance(centers2d[0], torch.Tensor) else None)
        gt_bboxes = _ensure_tensor_list(gt_bboxes, torch.float32, center_device, empty_shape=(0, 4)) if gt_bboxes else []
        centers2d = _ensure_tensor_list(centers2d, torch.float32, center_device, empty_shape=(0, 2)) if centers2d else []
        depths = _ensure_tensor_list(depths, torch.float32, center_device, empty_shape=(0,)) if depths else []

        loss_inputs = [gt_bboxes_clean, gt_labels_clean, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        if self.with_img_roi_head:
            loss2d_inputs = [gt_bboxes, gt_labels, centers2d, depths, outs_roi, img_metas]
            losses2d = self.img_roi_head.loss(*loss2d_inputs)
            losses.update(losses2d)
        return losses

    def forward(self, mode="loss", **data):
        self.stack_tensors(data)
        if mode == "loss":
            return self.forward_train(**data)
        if mode == "predict":
            with autocast(dtype=None, cache_enabled=False):
                return self.forward_test(**data)
        raise NotImplementedError(f"Unsupported forward mode: {mode}")

    def forward_train(
        self,
        img_metas=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_labels=None,
        gt_bboxes=None,
        gt_bboxes_ignore=None,
        depths=None,
        centers2d=None,
        **data,
    ):
        if self.depth_branch is not None:
            data.setdefault("gt_depth", None)

        if isinstance(img_metas, list) and img_metas and isinstance(img_metas[0], list):
            img_metas = [metas[-1] for metas in img_metas]

        for key in list(data.keys()):
            if key != "gt_depth":
                value = data[key]
                if isinstance(value, torch.Tensor):
                    data[key] = self._select_latest_frame(value)

        rec_img = data["img"]
        if rec_img.dim() not in (4, 5):
            raise ValueError(f"Unexpected image tensor shape {rec_img.shape}")

        rec_img_feats, pred_depths = self.extract_feat(rec_img, return_depth=True)
        data["img_feats"] = rec_img_feats

        losses = self.forward_pts_train(
            gt_bboxes_3d,
            gt_labels_3d,
            gt_bboxes,
            gt_labels,
            img_metas,
            centers2d,
            pred_depths,
            **data,
        )
        if pred_depths is not None and data.get("gt_depth") is not None:
            losses["loss_dense_depth"] = self.depth_branch.loss(pred_depths, data["gt_depth"])
        return losses

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def forward_test(self, img_metas, **data):
        assert isinstance(img_metas, list)
        if img_metas and isinstance(img_metas[0], list):
            img_metas = [metas[-1] for metas in img_metas]

        if "img" in data:
            value = data["img"]
            if isinstance(value, list):
                data["img"] = value[0]
            elif isinstance(value, torch.Tensor):
                data["img"] = self._select_latest_frame(value.unsqueeze(0)).unsqueeze(0)

        for key in list(data.keys()):
            if key not in ["img", "gt_bboxes_3d", "gt_bboxes", "centers2d", "gt_depth"]:
                value = data[key]
                if isinstance(value, list):
                    data[key] = value[0]
                elif isinstance(value, torch.Tensor) and value.dim() > 1:
                    data[key] = value[0]
        return self.simple_test(img_metas, **data)

    def simple_test_pts(self, img_metas, **data):
        location = self.prepare_location(img_metas, **data)
        outs_roi = self.forward_roi_head(location, **data)
        bbox_dict = self.img_roi_head.get_bboxes(outs_roi)
        outs_roi.update(bbox_dict)

        if img_metas[0]["scene_token"] != self.prev_scene_token:
            self.prev_scene_token = img_metas[0]["scene_token"]
            data["prev_exists"] = data["img"].new_zeros(1)
            self.pts_bbox_head.reset_memory()
        else:
            data["prev_exists"] = data["img"].new_ones(1)

        outs = self.pts_bbox_head(img_metas, outs_roi, **data)
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas)
        bbox_results = [bbox3d2result(bboxes, scores, labels) for bboxes, scores, labels in bbox_list]
        return bbox_results, bbox_dict["bbox_list"]

    def simple_test(self, img_metas, **data):
        data["img_feats"], _ = self.extract_feat(data["img"], return_depth=True)
        bbox_pts, _ = self.simple_test_pts(img_metas, **data)
        results: List[Det3DDataSample] = []
        for meta, pts_bbox in zip(img_metas, bbox_pts):
            data_sample = Det3DDataSample()
            meta_clean = meta.copy()
            for key in ["sample_idx", "scene_token", "frame_idx", "timestamp"]:
                value = meta_clean.get(key)
                if isinstance(value, list) and value:
                    meta_clean[key] = value[-1]
            data_sample.set_metainfo(meta_clean)

            pred_instances_3d = InstanceData()
            pred_instances_3d.bboxes_3d = pts_bbox["bboxes_3d"]
            pred_instances_3d.scores_3d = pts_bbox["scores_3d"]
            pred_instances_3d.labels_3d = pts_bbox["labels_3d"]
            data_sample.pred_instances_3d = pred_instances_3d

            # NuScenes evaluator expects a 2D prediction container even when
            # the head operates in 3D-only mode. Provide an empty scaffold so
            # downstream metric code can safely access the key.
            data_sample.pred_instances = InstanceData()

            results.append(data_sample)

        return results

    def train(self, mode: bool = True):
        if self.training != mode:
            self.pts_bbox_head.reset_memory()
        return super().train(mode)
