import numpy as np
from mmcv.transforms import to_tensor
from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures.points import BasePoints


@TRANSFORMS.register_module(force=True)
class PETRFormatBundle3D:
    """Formatting bundle tailored for PETR-style Far3D pipelines."""

    def __init__(self, class_names, collect_keys, with_gt=True, with_label=True):
        self.class_names = class_names
        self.collect_keys = collect_keys
        self.with_gt = with_gt
        self.with_label = with_label

    def __call__(self, results):
        if "points" in results:
            assert isinstance(results["points"], BasePoints)
            results["points"] = results["points"].tensor

        for key in self.collect_keys:
            if key in ["timestamp", "img_timestamp"]:
                results[key] = to_tensor(np.asarray(results[key], dtype=np.float64))
            else:
                results[key] = to_tensor(np.asarray(results[key], dtype=np.float32))

        if self.with_gt:
            if "gt_bboxes_3d_mask" in results:
                mask = results["gt_bboxes_3d_mask"]
                results["gt_bboxes_3d"] = results["gt_bboxes_3d"][mask]
                if "gt_names_3d" in results:
                    results["gt_names_3d"] = results["gt_names_3d"][mask]
                if "centers2d" in results:
                    results["centers2d"] = results["centers2d"][mask]
                if "depths" in results:
                    results["depths"] = results["depths"][mask]
            if "gt_bboxes_mask" in results:
                mask = results["gt_bboxes_mask"]
                if "gt_bboxes" in results:
                    results["gt_bboxes"] = results["gt_bboxes"][mask]
                if "gt_names" in results:
                    results["gt_names"] = results["gt_names"][mask]
            if self.with_label:
                if "gt_names" in results and len(results["gt_names"]) == 0:
                    results["gt_labels"] = np.array([], dtype=np.int64)
                elif "gt_names" in results and isinstance(results["gt_names"][0], list):
                    results["gt_labels"] = [
                        np.asarray([self.class_names.index(n) for n in names], dtype=np.int64)
                        for names in results["gt_names"]
                    ]
                elif "gt_names" in results:
                    results["gt_labels"] = np.asarray(
                        [self.class_names.index(n) for n in results["gt_names"]], dtype=np.int64
                    )
                if "gt_names_3d" in results:
                    results["gt_labels_3d"] = np.asarray(
                        [self.class_names.index(n) for n in results["gt_names_3d"]], dtype=np.int64
                    )
        return results

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(class_names={self.class_names}, "
            f"collect_keys={self.collect_keys}, with_gt={self.with_gt}, with_label={self.with_label})"
        )
