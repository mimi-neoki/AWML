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

import gc
import math
import os
import pickle
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.registry import DATASETS

from autoware_ml.detection3d.datasets.t4dataset import T4Dataset


def convert_to_torch(data):
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data)
    if isinstance(data, list):
        return [convert_to_torch(item) for item in data]
    if isinstance(data, dict):
        return {key: convert_to_torch(value) for key, value in data.items()}
    if isinstance(data, tuple):
        return tuple(convert_to_torch(item) for item in data)
    if isinstance(data, set):
        return {convert_to_torch(item) for item in data}
    return data


def invert_matrix_egopose_numpy(egopose):
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix


def convert_egopose_to_matrix_numpy(rotation, translation):
    transformation_matrix = np.zeros((4, 4), dtype=np.float32)
    transformation_matrix[:3, :3] = rotation
    transformation_matrix[:3, 3] = translation
    transformation_matrix[3, 3] = 1.0
    return transformation_matrix


@DATASETS.register_module()
class CustomNuScenesDataset(T4Dataset):
    r"""NuScenes Dataset wrapper for Far3D."""

    def __init__(
        self,
        collect_keys: List[str],
        seq_mode: bool = True,
        seq_split_num: int | str = 1,
        num_frame_losses: int = 1,
        queue_length: int = 8,
        random_length: int = 0,
        camera_order: List[str] | None = None,
        metainfo: Dict = {},
        filter_empty_gt: bool = False,
        *args,
        **kwargs,
    ):
        NuScenesDataset.METAINFO = metainfo
        super().__init__(metainfo=metainfo, filter_empty_gt=filter_empty_gt, *args, **kwargs)
        assert seq_mode, "Far3D supports only sequential mode training"
        self.queue_length = queue_length
        self.collect_keys = collect_keys
        self.random_length = random_length
        self.num_frame_losses = num_frame_losses
        self.seq_mode = seq_mode
        if seq_mode:
            self.num_frame_losses = 1
            self.queue_length = 1
            self.seq_split_num = seq_split_num
            self.random_length = 0
            self._set_group_indices()
        self.camera_order = camera_order
        self.filter_empty_gt = filter_empty_gt

    def _validate_entry(self, info) -> bool:
        if not all([x["img_path"] and os.path.exists(x["img_path"]) for x in info["images"].values()]):
            return False
        return True

    def _set_group_indices(self):
        res = []
        curr_sequence = 0
        for idx in range(len(self)):
            if idx != 0 and len(self.get_data_info(idx).get("lidar_sweeps", [])) == 0:
                curr_sequence += 1
            res.append(curr_sequence)
        flag = np.array(res, dtype=np.int64)
        bin_counts = np.bincount(flag)
        new_flags = []
        curr_new_flag = 0
        for curr_flag in range(len(bin_counts)):
            curr_sequence_length = np.array(
                list(range(0, bin_counts[curr_flag], math.ceil(bin_counts[curr_flag] / self.seq_split_num)))
                + [bin_counts[curr_flag]]
            )
            for sub_seq_idx in curr_sequence_length[1:] - curr_sequence_length[:-1]:
                for _ in range(sub_seq_idx):
                    new_flags.append(curr_new_flag)
                curr_new_flag += 1
        assert len(new_flags) == len(flag)
        assert len(np.bincount(new_flags)) == len(np.bincount(flag)) * self.seq_split_num
        self.flag = np.array(new_flags, dtype=np.int64)

    def _serialize_data(self) -> Tuple[np.ndarray, np.ndarray]:
        def _serialize(data):
            buffer = pickle.dumps(data, protocol=4)
            return np.frombuffer(buffer, dtype=np.uint8)

        sort_items = [x["sample_idx"] for x in self.data_list]
        for i in range(len(self.data_list)):
            self.data_list[i]["pre_sample_idx"] = i
        argsorted_indices = sorted(list(range(len(sort_items))), key=lambda i: sort_items[i])
        self.data_list = [self.data_list[i] for i in argsorted_indices if self._validate_entry(self.data_list[i])]
        data_list = [_serialize(x) for x in self.data_list]
        address_list = np.asarray([len(x) for x in data_list], dtype=np.int64)
        data_address: np.ndarray = np.cumsum(address_list)
        data_bytes = np.concatenate(data_list)
        self.data_list.clear()
        gc.collect()
        return data_bytes, data_address

    def _validate_data(self, queue):
        assert all(x["scene_token"] == queue[0]["scene_token"] for x in queue), "All frames must share a scene"

    def prepare_temporal_data(self, index):
        input_dict = self.get_annot_info(index)
        if self.seq_mode:
            input_dict.update(dict(prev_exists=self.flag[index - 1] == self.flag[index]))
        else:
            raise NotImplementedError("Sliding window is not implemented for nuScenes")
        example = self.pipeline(input_dict)
        queue = [example]

        for k in range(self.num_frame_losses):
            if self.filter_empty_gt and (queue[-k - 1] is None or ~(queue[-k - 1]["gt_labels_3d"] != -1).any()):
                return None

        self._validate_data(queue)
        return self._union2one(queue)

    def _union2one(self, queue):
        updated = {}
        for key in self.collect_keys:
            if key != "img_metas":
                updated[key] = torch.stack([each[key] for each in queue])
            else:
                updated[key] = [each[key] for each in queue]

        if "img_metas" not in updated and queue and "img_metas" in queue[0]:
            updated["img_metas"] = [each["img_metas"] for each in queue]

        for key in [
            "gt_bboxes_3d",
            "gt_labels_3d",
            "gt_bboxes",
            "gt_labels",
            "centers2d",
            "depths",
        ]:
            if key == "gt_bboxes_3d":
                updated[key] = [each[key] for each in queue]
            else:
                updated[key] = [convert_to_torch(each.get(key)) for each in queue]
        return updated

    def get_annot_info(self, index):
        info = super().get_data_info(index)
        e2g_matrix = np.array(info["ego2global"])
        l2e_matrix = np.array(info["lidar_points"]["lidar2ego"])
        ego_pose = e2g_matrix @ l2e_matrix
        ego_pose_inv = invert_matrix_egopose_numpy(ego_pose)
        lidar_points = info.get("lidar_points", {})
        pts_filename = lidar_points.get("lidar_path")
        sweeps = lidar_points.get("lidar_sweeps", lidar_points.get("sweeps", []))

        input_dict = dict(
            pts_filename=pts_filename,
            sweeps=sweeps,
            ego_pose=ego_pose,
            ego_pose_inv=ego_pose_inv,
            prev_idx=info.get("prev", None),
            next_idx=info.get("next", None),
            scene_token=None,
            frame_idx=info["token"],
            timestamp=info["timestamp"],
            l2e_matrix=l2e_matrix,
            e2g_matrix=e2g_matrix,
        )

        if self.modality["use_camera"]:
            image_paths = []
            lidar2img_rts = []
            intrinsics = []
            extrinsics = []
            img_timestamp = []

            gt_bboxes = []
            centers2d = []
            gt_labels = []
            depths = []

            if self.camera_order:
                camera_order = self.camera_order
            else:
                camera_order = list(info["images"].keys())
                if not self.test_mode:
                    random.shuffle(camera_order)

            info["images"] = {x: info["images"][x] for x in camera_order}

            for cam_type in info["images"]:
                cam_info = info["images"][cam_type]
                img_timestamp.append(cam_info["timestamp"])
                image_paths.append(cam_info["img_path"])
                intrinsic_mat = np.array(cam_info["cam2img"])
                extrinsic_mat = np.array(cam_info["lidar2cam"])
                intrinsics.append(intrinsic_mat)
                extrinsics.append(extrinsic_mat)

                cam_ann = info["cam_instances"].get(cam_type, [])
                if cam_ann:
                    gt_bboxes.append(np.array([x["bbox"] for x in cam_ann]))
                    centers2d.append(np.array([x["center_2d"] for x in cam_ann]))
                    gt_labels.append(np.array([x["bbox_label"] for x in cam_ann]))
                    depths.append(np.array([x["depth"] for x in cam_ann]))
                else:
                    gt_bboxes.append(np.zeros((0, 4), dtype=np.float32))
                    centers2d.append(np.zeros((0, 2), dtype=np.float32))
                    gt_labels.append(np.zeros((0,), dtype=np.int64))
                    depths.append(np.zeros((0,), dtype=np.float32))

                lidar2img_rts.append(np.concatenate([intrinsic_mat @ extrinsic_mat[:3, :], np.array([[0, 0, 0, 1]])]))

            input_dict.update(
                dict(
                    images=info["images"],
                    img_timestamp=img_timestamp,
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    intrinsics=intrinsics,
                    extrinsics=extrinsics,
                    img_metas=dict(
                        scene_token=None,
                        sample_idx=info.get("sample_idx", -1),
                        sample_token=info["token"],
                        filenames=image_paths,
                        box_type_3d=self.box_type_3d,
                        box_mode_3d=self.box_mode_3d,
                    ),
                    gt_bboxes=gt_bboxes,
                    centers2d=centers2d,
                    gt_labels=gt_labels,
                    depths=depths,
                )
            )

        annos = self.parse_ann_info(info)
        if annos is not None:
            input_dict.update(annos)
        else:
            input_dict["gt_bboxes_3d"] = None
            input_dict["gt_labels_3d"] = None

        input_dict["gt_bboxes"] = gt_bboxes
        input_dict["centers2d"] = centers2d
        input_dict["gt_labels"] = gt_labels
        input_dict["depths"] = depths

        return input_dict

    def prepare_data(self, idx):
        return self.prepare_temporal_data(idx)
