import numpy as np
import torch
import torch.nn.functional as F
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class AV2DownsampleQuantizeInstanceDepthmap:
    """Downsample and quantize instance depth maps for Far3D."""

    def __init__(self, downsample=8, depth_config=None):
        depth_config = depth_config or {}
        self.downsample = downsample
        self.depth_min = depth_config.get("depth_min", 1e-1)
        self.depth_max = depth_config.get("depth_max", 110.0)
        self.num_bins = depth_config.get("num_depth_bins", 50)

    def __call__(self, results):
        gt_boxes2d = results["gt_bboxes"]
        gt_center_depth = results["depths"]
        img_shape = results["img_shape"][0]
        height, width = int(img_shape[0] / self.downsample), int(img_shape[1] / self.downsample)

        depth_maps, fg_mask = self.build_target_depth_from_3dcenter(gt_boxes2d, gt_center_depth, (height, width))
        depth_target = self.bin_depths(depth_maps, mode="LID", depth_min=self.depth_min, depth_max=self.depth_max, num_bins=self.num_bins, target=True)
        results["ins_depthmap"] = depth_target
        results["ins_depthmap_mask"] = fg_mask
        results.setdefault("img_metas", {})["ins_depthmap"] = depth_target
        results["img_metas"]["ins_depthmap_mask"] = fg_mask
        return results

    def build_target_depth_from_3dcenter(self, gt_boxes2d, gt_center_depth, hw):
        height, width = hw
        batch = len(gt_boxes2d)
        depth_maps = torch.zeros((batch, height, width), dtype=torch.float32)
        fg_mask = torch.zeros_like(depth_maps, dtype=torch.bool)

        for b in range(batch):
            centers_depth = torch.from_numpy(gt_center_depth[b]) if isinstance(gt_center_depth[b], np.ndarray) else gt_center_depth[b]
            if len(gt_boxes2d[b]) == 0:
                continue
            boxes = torch.from_numpy(gt_boxes2d[b]) if isinstance(gt_boxes2d[b], np.ndarray) else gt_boxes2d[b]
            boxes = boxes / self.downsample
            boxes[:, :2] = torch.floor(boxes[:, :2])
            boxes[:, 2:] = torch.ceil(boxes[:, 2:])
            boxes = boxes.long()
            for n in range(boxes.shape[0]):
                u1, v1, u2, v2 = boxes[n]
                u1, v1 = max(u1, 0), max(v1, 0)
                u2, v2 = min(u2, width), min(v2, height)
                depth_maps[b, v1:v2, u1:u2] = centers_depth[n]
                fg_mask[b, v1:v2, u1:u2] = True
        return depth_maps, fg_mask

    def bin_depths(self, depth_map, mode="LID", depth_min=1e-3, depth_max=60.0, num_bins=80, target=False):
        if mode == "UD":
            bin_size = (depth_max - depth_min) / num_bins
            indices = (depth_map - depth_min) / bin_size
        elif mode == "LID":
            indices = num_bins * (torch.log(depth_map.clamp(min=depth_min)) - torch.log(torch.tensor(depth_min))) / (
                torch.log(torch.tensor(depth_max)) - torch.log(torch.tensor(depth_min))
            )
        elif mode == "SID":
            indices = num_bins * (torch.log(depth_map) - torch.log(torch.tensor(depth_min))) / (
                torch.log(torch.tensor(depth_max)) - torch.log(torch.tensor(depth_min))
            )
        else:
            raise ValueError(f"Unsupported discretization mode {mode}")

        indices = torch.where(torch.isfinite(indices), indices, torch.zeros_like(indices))
        indices = indices.clamp(min=0, max=num_bins - 1)
        if target:
            indices = F.one_hot(indices.long(), num_classes=num_bins)
        return indices.float()
