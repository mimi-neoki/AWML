import torch
import torch.nn as nn
from contextlib import contextmanager

from mmengine.optim.optimizer.amp_optimizer_wrapper import AmpOptimWrapper, OptimWrapper
from mmengine.registry import OPTIM_WRAPPERS


@OPTIM_WRAPPERS.register_module(force=True)
class NoCacheAmpOptimWrapper(AmpOptimWrapper):
    """AMP wrapper that disables the internal cudnn cache to avoid zero grads."""

    @contextmanager
    def optim_context(self, model: nn.Module):
        from mmengine.runner.amp import autocast

        with super().optim_context(model), autocast(dtype=self.cast_dtype, cache_enabled=False):
            yield

    def backward(self, loss: torch.Tensor, **kwargs):
        self.loss_scaler.scale(loss).backward(**kwargs)
        self._inner_count += 1


@OPTIM_WRAPPERS.register_module(force=True)
class DebugOptimWrapper(OptimWrapper):
    """Optim wrapper variant that wraps backward in anomaly detection."""

    def backward(self, loss: torch.Tensor, **kwargs) -> None:
        with torch.autograd.detect_anomaly():
            loss.backward(**kwargs)
        self._inner_count += 1
