# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
#  Modified for Far3D
# ------------------------------------------------------------------------

import mmcv
import numpy as np
import pyquaternion
import torch
from mmcv.transforms import Compose
from mmdet3d.registry import TRANSFORMS
from mmpretrain.registry import TRANSFORMS as TRANSFORMS_MMPRETRAIN
from PIL import Image


@TRANSFORMS.register_module()
class PadMultiViewImage:
    """Pad the multi-view image.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        assert size is not None or size_divisor is not None
        assert size_divisor is None or size is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        imgs = []
        for img in results["img"]:
            if hasattr(img, "cpu"):
                imgs.append(img.cpu().numpy())
            else:
                imgs.append(np.asarray(img))

        if self.size is not None:
            padded_img = [mmcv.impad(img, shape=self.size, pad_val=self.pad_val) for img in imgs]
        elif self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(img, self.size_divisor, pad_val=self.pad_val) for img in imgs]
        results["img_shape"] = [img.shape for img in padded_img]
        results["img"] = padded_img
        results.setdefault("img_metas", {})["pad_shape"] = results["img"][0].shape
        results["img_metas"]["pad_fix_size"] = self.size
        results["img_metas"]["pad_size_divisor"] = self.size_divisor

    def __call__(self, results):
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(size={self.size}, "
        repr_str += f"size_divisor={self.size_divisor}, "
        repr_str += f"pad_val={self.pad_val})"
        return repr_str


@TRANSFORMS.register_module()
class NormalizeMultiviewImage(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        results["img"] = torch.stack(
            [
                torch.tensor(mmcv.imnormalize(img, self.mean, self.std, self.to_rgb).transpose(2, 0, 1))
                for img in results["img"]
            ]
        )
        results["img_norm_cfg"] = dict(mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})"
        return repr_str


@TRANSFORMS.register_module()
class ResizeCropFlipRotImage:
    def __init__(self, data_aug_conf=None, with_2d=True, filter_invisible=True, training=True):
        self.data_aug_conf = data_aug_conf
        self.training = training
        self.min_size = 2.0
        self.with_2d = with_2d
        self.filter_invisible = filter_invisible

    def __call__(self, results):

        imgs = results["img"]
        H, W = imgs[0].shape[:2]
        N = len(imgs)
        new_imgs = []
        new_gt_bboxes = []
        new_centers_2d = []
        new_gt_labels = []
        new_depths = []
        assert self.data_aug_conf["rot_lim"] == (0.0, 0.0), "Rotation is not currently supported"

        resize, resize_dims, crop, flip, rotate = self._sample_augmentation(H, W)

        for i in range(N):
            img = Image.fromarray(np.uint8(imgs[i]))
            img, ida_mat = self._img_transform(
                img,
                resize=resize,
                resize_dims=resize_dims,
                crop=crop,
                flip=flip,
                rotate=rotate,
            )
            if self.with_2d:
                gt_bboxes = results["gt_bboxes"][i]
                centers_2d = results["centers2d"][i]
                gt_labels = results["gt_labels"][i]
                depths = results["depths"][i]
                if len(gt_bboxes) != 0:
                    gt_bboxes, centers_2d, gt_labels, depths = self._bboxes_transform(
                        gt_bboxes,
                        centers_2d,
                        gt_labels,
                        depths,
                        resize=resize,
                        crop=crop,
                        flip=flip,
                    )
                if len(gt_bboxes) != 0 and self.filter_invisible:
                    gt_bboxes, centers_2d, gt_labels, depths = self._filter_invisible(
                        gt_bboxes, centers_2d, gt_labels, depths
                    )

                new_gt_bboxes.append(gt_bboxes)
                new_centers_2d.append(centers_2d)
                new_gt_labels.append(gt_labels)
                new_depths.append(depths)

            new_imgs.append(np.array(img).astype(np.float32))
            results["intrinsics"][i][:3, :3] = ida_mat @ results["intrinsics"][i]

        if self.with_2d:
            results["gt_bboxes"] = new_gt_bboxes
            results["centers2d"] = new_centers_2d
            results["gt_labels"] = new_gt_labels
            results["depths"] = new_depths
        results["img"] = new_imgs
        results["lidar2img"] = [
            np.concatenate([results["intrinsics"][i] @ results["extrinsics"][i][:3, :], np.array([[0, 0, 0, 1]])])
            for i in range(len(results["extrinsics"]))
        ]

        return results

    def _sample_augmentation(self, H, W):
        data_aug_conf = self.data_aug_conf
        fH, fW = data_aug_conf["final_dim"]
        resize = np.random.uniform(*data_aug_conf["resize_lim"])
        resize_dims = (int(H * resize), int(W * resize))
        newH, newW = resize_dims
        crop_h = int((1 - data_aug_conf["bot_pct_lim"][1]) * (newH - fH))
        crop_w = int(np.random.uniform(0, max(0, newW - fW)))
        crop = (crop_w, crop_h)
        flip = bool(np.random.rand() > 0.5) if data_aug_conf["rand_flip"] else False
        rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def _img_transform(self, img, resize, resize_dims, crop, flip=False, rotate=0, depthmap=None):
        img = img.resize(resize_dims)
        if depthmap is not None:
            depthmap = depthmap.resize(resize_dims, resample=Image.NEAREST)
        img = img.crop((crop[0], crop[1], crop[0] + self.data_aug_conf["final_dim"][1], crop[1] + self.data_aug_conf["final_dim"][0]))
        if depthmap is not None:
            depthmap = depthmap.crop((
                crop[0],
                crop[1],
                crop[0] + self.data_aug_conf["final_dim"][1],
                crop[1] + self.data_aug_conf["final_dim"][0],
            ))
        ida_mat = np.eye(3)
        ida_mat[0, 0] = self.data_aug_conf["final_dim"][1] / resize_dims[1]
        ida_mat[1, 1] = self.data_aug_conf["final_dim"][0] / resize_dims[0]
        ida_mat[0, 2] = -crop[0] * ida_mat[0, 0]
        ida_mat[1, 2] = -crop[1] * ida_mat[1, 1]
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
            ida_mat = ida_mat @ np.array([[-1, 0, self.data_aug_conf["final_dim"][1]], [0, 1, 0], [0, 0, 1]])
            if depthmap is not None:
                depthmap = depthmap.transpose(method=Image.FLIP_LEFT_RIGHT)
        if rotate != 0:
            raise NotImplementedError("Rotation augmentation not supported.")
        return img, ida_mat

    def _bboxes_transform(self, bboxes, centers2d, gt_labels, depths, resize, crop, flip):
        assert len(bboxes) == len(centers2d) == len(gt_labels) == len(depths)
        fH, fW = self.data_aug_conf["final_dim"]
        bboxes = bboxes * resize
        bboxes[:, 0] = bboxes[:, 0] - crop[0]
        bboxes[:, 1] = bboxes[:, 1] - crop[1]
        bboxes[:, 2] = bboxes[:, 2] - crop[0]
        bboxes[:, 3] = bboxes[:, 3] - crop[1]
        bboxes[:, 0] = np.clip(bboxes[:, 0], 0, fW)
        bboxes[:, 2] = np.clip(bboxes[:, 2], 0, fW)
        bboxes[:, 1] = np.clip(bboxes[:, 1], 0, fH)
        bboxes[:, 3] = np.clip(bboxes[:, 3], 0, fH)
        keep = ((bboxes[:, 2] - bboxes[:, 0]) >= self.min_size) & ((bboxes[:, 3] - bboxes[:, 1]) >= self.min_size)
        bboxes = bboxes[keep]
        centers2d = centers2d[keep]
        gt_labels = gt_labels[keep]
        depths = depths[keep]
        if flip:
            centers2d[:, 0] = fW - centers2d[:, 0]
            tmp = bboxes[:, 0].copy()
            bboxes[:, 0] = fW - bboxes[:, 2]
            bboxes[:, 2] = fW - tmp
        return bboxes, centers2d, gt_labels, depths

    def _filter_invisible(self, bboxes, centers2d, gt_labels, depths):
        mask = (bboxes[:, 2] - bboxes[:, 0] > 0) & (bboxes[:, 3] - bboxes[:, 1] > 0)
        return bboxes[mask], centers2d[mask], gt_labels[mask], depths[mask]


@TRANSFORMS.register_module()
class ConvertTo3dGlobal:
    def __call__(self, results):
        box = results["gt_bboxes_3d"]
        box.tensor[:, :3] = box.gravity_center
        l2e_matrix = results["l2e_matrix"]
        e2g_matrix = results["e2g_matrix"]

        box.rotate(l2e_matrix[:3, :3])
        box.translate(l2e_matrix[:3, 3])
        box.rotate(e2g_matrix[:3, :3])
        box.translate(e2g_matrix[:3, 3])
        results["gt_bboxes_3d"] = box
        return results


@TRANSFORMS.register_module()
class Filter2DByRange:
    def __init__(self, range_2d: float = 61.2):
        self.range_2d = range_2d

    def __call__(self, results):
        for i in range(len(results["img"])):
            mask = results["depths"][i] < self.range_2d
            results["centers2d"][i] = results["centers2d"][i][mask]
            results["gt_labels"][i] = results["gt_labels"][i][mask]
            results["gt_bboxes"][i] = results["gt_bboxes"][i][mask]
            results["depths"][i] = results["depths"][i][mask]
        return results


@TRANSFORMS.register_module()
class ImageAugmentation:
    def __init__(self, transforms: list, p: float = 0.75):
        self.transforms = Compose([TRANSFORMS_MMPRETRAIN.build(t) for t in transforms])
        self.p = p

    def __call__(self, results):
        if self.transforms:
            for i, image in enumerate(results["img"]):
                if np.random.rand() < self.p:
                    results["img"][i] = self.transforms({"img": image.astype(np.uint8)})["img"]
        return results


@TRANSFORMS.register_module()
class GlobalRotScaleTransImage:
    def __init__(self, rot_range=(-0.3925, 0.3925), translation_std=(0, 0, 0), scale_ratio_range=(0.95, 1.05), reverse_angle=True, training=True):
        self.rot_range = rot_range
        self.translation_std = translation_std
        self.scale_ratio_range = scale_ratio_range
        self.reverse_angle = reverse_angle
        self.training = training

    def __call__(self, results):
        if not self.training:
            return results

        rot_angle = np.random.uniform(*self.rot_range)
        scale_ratio = np.random.uniform(*self.scale_ratio_range)
        self._rotate_xyz(results, rot_angle)
        self._scale_xyz(results, scale_ratio)
        return results

    def _rotate_xyz(self, results, angle):
        if self.reverse_angle:
            angle = -angle
        cosa = np.cos(angle)
        sina = np.sin(angle)
        rot_mat = torch.tensor([[cosa, -sina, 0, 0], [sina, cosa, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        rot_mat_inv = torch.inverse(rot_mat)

        results["ego_pose"] = (torch.tensor(results["ego_pose"]).float() @ rot_mat_inv).numpy()
        results["ego_pose_inv"] = (rot_mat @ torch.tensor(results["ego_pose_inv"]).float()).numpy()

        for view in range(len(results["extrinsics"])):
            results["extrinsics"][view] = (torch.tensor(results["extrinsics"][view]).float() @ rot_mat_inv).numpy()
            results["lidar2img"][view] = (torch.tensor(results["lidar2img"][view]).float() @ rot_mat_inv).numpy()

    def _scale_xyz(self, results, scale_ratio):
        scale_mat = torch.tensor(
            [[scale_ratio, 0, 0, 0], [0, scale_ratio, 0, 0], [0, 0, scale_ratio, 0], [0, 0, 0, 1]]
        )
        scale_mat_inv = torch.inverse(scale_mat)

        results["ego_pose"] = (torch.tensor(results["ego_pose"]).float() @ scale_mat_inv).numpy()
        results["ego_pose_inv"] = (scale_mat @ torch.tensor(results["ego_pose_inv"]).float()).numpy()

        for view in range(len(results["extrinsics"])):
            results["extrinsics"][view] = (torch.tensor(results["extrinsics"][view]).float() @ scale_mat_inv).numpy()
            results["lidar2img"][view] = (torch.tensor(results["lidar2img"][view]).float() @ scale_mat_inv).numpy()
