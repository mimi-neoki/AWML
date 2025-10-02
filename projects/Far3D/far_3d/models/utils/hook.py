from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.registry import HOOKS

@HOOKS.register_module()
class UseGtDepthHook(Hook):
    def __init__(
        self,
        stop_gt_depth_iter=0,
        stop_iter=0,
    ):
        self.stop_gt_depth_iter = stop_gt_depth_iter
        self.stop_iter = stop_iter

    def before_train_iter(self, runner, batch_idx=None, data_batch=None):
        cur_iter = runner.iter
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        pts_bbox_head = getattr(model, "pts_bbox_head", None)
        if pts_bbox_head is None:
            return
        if cur_iter >= self.stop_gt_depth_iter:
            setattr(pts_bbox_head, "flag_disable_gt_depth", True)
        if cur_iter >= self.stop_iter:
            setattr(pts_bbox_head, "loss_flag", False)
