import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Iterator, Optional, Sized

from mmengine.dist import get_dist_info, sync_random_seed
from mmengine.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module(force=True)
class GroupStreamingSampler(Sampler):
    """Sampler that groups frames by sequence id to keep temporal streams aligned."""

    def __init__(
        self,
        dataset: Sized,
        batch_size: int = 8,
        shuffle: bool = True,
        seed: Optional[int] = 10,
        pad_sequences: bool = False,
        trim_sequences: bool = False,
        random_drop_probability: float = 0.0,
    ) -> None:
        self.random_drop_probability = random_drop_probability
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size

        self.dataset = dataset
        self.shuffle = shuffle

        if seed is None:
            seed = sync_random_seed()
        self.seed = seed
        self.epoch = 0

        self.batch_size = batch_size
        self.pad_sequences = pad_sequences
        self.trim_sequences = trim_sequences
        self.indices = {}

        self._set_group_indices()
        self._compute_indices(self.epoch)

    def _set_group_indices(self) -> None:
        unique_groups = np.unique(self.dataset.flag)
        group_indices = {i: [] for i in unique_groups}
        for idx, flag in enumerate(self.dataset.flag):
            group_indices[flag].append(idx)
        self.group_indices = list(group_indices.values())

    def _compute_indices(self, epoch: int) -> None:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + epoch)
            chosen_indices = torch.randperm(len(self.group_indices), generator=generator).tolist()
        else:
            chosen_indices = torch.arange(len(self.group_indices)).tolist()

        self.indices[self.epoch] = []
        for rank in range(self.world_size):
            shuffled = chosen_indices[rank:: self.world_size]
            selected_groups = [self.group_indices[i] for i in shuffled]

            batch_groups = [[] for _ in range(self.batch_size)]
            for i, group in enumerate(selected_groups):
                batch_groups[i % self.batch_size].extend(
                    [sample for pos, sample in enumerate(group)
                     if pos == 0 or np.random.rand() > self.random_drop_probability]
                )

            indices = []
            while all(batch_groups[i] for i in range(self.batch_size)):
                for i in range(self.batch_size):
                    indices.append(batch_groups[i].pop(0))
            self.indices[self.epoch].append(indices)

        if self.pad_sequences:
            max_length = max(len(ind) for ind in self.indices[self.epoch])
            for i in range(len(self.indices[self.epoch])):
                pad_value = self.indices[self.epoch][i][-1]
                self.indices[self.epoch][i] += [pad_value] * (max_length - len(self.indices[self.epoch][i]))
        elif self.trim_sequences:
            min_length = min(len(ind) for ind in self.indices[self.epoch])
            for i in range(self.world_size):
                self.indices[self.epoch][i] = self.indices[self.epoch][i][:min_length]

    def __iter__(self) -> Iterator[int]:
        if self.epoch + 1 not in self.indices:
            self._compute_indices(self.epoch + 1)
        return iter(self.indices[self.epoch][self.rank])

    def __len__(self) -> int:
        return len(self.indices[self.epoch][self.rank])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
