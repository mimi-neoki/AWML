import copy
import warnings

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import (
    TransformerLayerSequence,
    build_attention,
    build_feedforward_network,
    build_transformer_layer_sequence,
)
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
from mmengine.model import BaseModule, constant_init, xavier_init
from mmengine.registry import MODELS
from torch.nn import ModuleList

warnings.filterwarnings("ignore")


def get_global_pos(points, pc_range):
    points = points * (pc_range[3:6] - pc_range[0:3]) + pc_range[0:3]
    return points


@MODELS.register_module(force=True)
class Detr3DTransformer(BaseModule):
    """Implements the Detr3D transformer."""

    def __init__(self, decoder=None, init_cfg=None, **kwargs):
        super().__init__(init_cfg)
        self.decoder = build_transformer_layer_sequence(decoder)

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if hasattr(m, "init_weight"):
                m.init_weight()

    def forward(
        self,
        query,
        query_pos,
        feat_flatten,
        spatial_flatten,
        level_start_index,
        temp_memory,
        temp_pos,
        attn_masks,
        reference_points,
        pc_range,
        data,
        img_metas,
    ):
        lidar2img = data["lidar2img"]

        inter_states = self.decoder(
            query=query,
            query_pos=query_pos,
            mlvl_feats=feat_flatten,
            temp_memory=temp_memory,
            temp_pos=temp_pos,
            reference_points=reference_points,
            spatial_flatten=spatial_flatten,
            level_start_index=level_start_index,
            pc_range=pc_range,
            lidar2img=lidar2img,
            img_metas=img_metas,
            attn_masks=attn_masks,
        )

        return inter_states


@MODELS.register_module(force=True)
class Detr3DTransformerDecoder(TransformerLayerSequence):
    """Decoder in DETR3D transformer."""

    def __init__(self, embed_dims, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embed_dims = embed_dims

    def forward(
        self,
        query,
        query_pos,
        mlvl_feats,
        temp_memory,
        temp_pos,
        reference_points,
        spatial_flatten,
        level_start_index,
        pc_range,
        lidar2img,
        img_metas,
        attn_masks,
    ):
        output = query
        intermediate = []
        if reference_points.dim() == 3:
            reference_points = reference_points.unsqueeze(2)
        reference_points = reference_points.permute(2, 0, 1, 3)

        for layer in self.layers:
            output = layer(
                output,
                query_pos,
                mlvl_feats,
                temp_memory,
                temp_pos,
                reference_points,
                spatial_flatten,
                level_start_index,
                pc_range,
                lidar2img,
                img_metas,
                attn_masks,
            )
            intermediate.append(output)

        return torch.stack(intermediate)


@MODELS.register_module(force=True)
class Detr3DTemporalDecoderLayer(BaseModule):
    def __init__(
        self,
        attn_cfgs,
        feedforward_channels,
        ffn_dropout,
        operation_order,
        embed_dims,
        with_cp=False,
        init_cfg=None,
        batch_first=True,
        **kwargs,
    ):
        super().__init__(init_cfg)
        if kwargs:
            warnings.warn(f"Ignoring unsupported args in Detr3DTemporalDecoderLayer: {list(kwargs.keys())}")
        self.operation_order = operation_order
        self.attentions = ModuleList()
        for attn_cfg in attn_cfgs:
            self.attentions.append(build_attention(attn_cfg))
        self.embed_dims = embed_dims
        self.with_cp = with_cp
        self.pre_norm = False
        self.batch_first = batch_first

        self.norms = ModuleList()
        for _ in range(len(operation_order)):
            if operation_order[_] == "norm":
                self.norms.append(build_norm_layer(dict(type="LN"), embed_dims)[1])

        self.ffns = ModuleList()
        self.ffns.append(
            build_feedforward_network(
                dict(
                    type="FFN",
                    embed_dims=embed_dims,
                    feedforward_channels=feedforward_channels,
                    num_fcs=2,
                    ffn_drop=ffn_dropout,
                    act_cfg=dict(type="ReLU", inplace=True),
                )
            )
        )

    def forward(
        self,
        query,
        query_pos,
        mlvl_feats,
        temp_memory,
        temp_pos,
        reference_points,
        spatial_flatten,
        level_start_index,
        pc_range,
        lidar2img,
        img_metas,
        attn_masks,
    ):
        def _inner_forward(query, query_pos):
            tmp_query = query
            norm_index = 0
            attn_index = 0
            ffn_index = 0

            for layer in self.operation_order:
                if layer == "self_attn":
                    query = self.attentions[attn_index](
                        query,
                        query,
                        query,
                        query_pos=query_pos,
                        attn_mask=attn_masks[attn_index] if attn_masks is not None else None,
                    )
                    attn_index += 1
                    query = query + tmp_query
                elif layer == "cross_attn":
                    query = self.attentions[attn_index](
                        query,
                        reference_points,
                        mlvl_feats,
                        lidar2img=lidar2img,
                        img_metas=img_metas,
                        spatial_shapes=spatial_flatten,
                        level_start_index=level_start_index,
                        temp_memory=temp_memory,
                        temp_pos=temp_pos,
                        pc_range=pc_range,
                        attn_mask=attn_masks[attn_index] if attn_masks is not None else None,
                    )
                    attn_index += 1
                elif layer == "norm":
                    query = self.norms[norm_index](query)
                    norm_index += 1
                elif layer == "ffn":
                    query = self.ffns[ffn_index](query)
                    ffn_index += 1
                else:
                    raise ValueError(f"Unknown operation {layer}")
            return query

        query = _inner_forward(query, query_pos)
        return query

    def init_weight(self):
        for module in self.modules():
            if module is self:
                continue
            if hasattr(module, "init_weight"):
                module.init_weight()


@MODELS.register_module(force=True)
class DeformableFeatureAggregationCuda(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_groups,
        num_levels,
        num_cams,
        dropout=0.1,
        num_pts=13,
        bias=2.0,
        im2col_step=64,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.num_levels = num_levels
        self.num_cams = num_cams
        self.dropout = nn.Dropout(dropout)
        self.num_pts = num_pts
        self.bias = bias
        self.im2col_step = im2col_step

        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.reference_points = nn.Linear(embed_dims, num_groups * num_levels * num_pts * 2)
        self.attention_weights = nn.Linear(embed_dims, num_groups * num_levels * num_pts)
        self.value_proj = nn.Linear(embed_dims, embed_dims)

        self._reset_parameters()

    def _reset_parameters(self):
        xavier_init(self.output_proj, distribution="uniform")
        xavier_init(self.value_proj, distribution="uniform")
        constant_init(self.reference_points, 0)
        constant_init(self.attention_weights, 0)
        self.reference_points.bias = nn.Parameter(self.bias * torch.ones_like(self.reference_points.bias))

    def forward(
        self,
        query,
        reference_points,
        mlvl_feats,
        lidar2img,
        img_metas,
        spatial_shapes,
        level_start_index,
        temp_memory,
        temp_pos,
        pc_range,
        attn_mask=None,
    ):
        bs, num_query, _ = query.shape
        device = query.device
        num_cams = lidar2img.shape[1]

        bn, num_value, _ = mlvl_feats.shape
        assert bn == bs * num_cams, (
            f"Unexpected img feature shape {mlvl_feats.shape} for bs={bs}, cams={num_cams}"
        )

        value = self.value_proj(mlvl_feats)
        value = value.view(bs, num_cams, num_value, self.num_groups, self.embed_dims // self.num_groups)
        value = value.reshape(bs, num_cams * num_value, self.num_groups, self.embed_dims // self.num_groups)

        sampling_offsets = self.reference_points(query).view(bs, num_query, self.num_groups, self.num_levels, self.num_pts, 2)
        sampling_offsets = sampling_offsets.unsqueeze(3).repeat(1, 1, 1, num_cams, 1, 1, 1)
        sampling_offsets = sampling_offsets.view(bs, num_query, self.num_groups, self.num_levels * num_cams, self.num_pts, 2)

        attention_raw = self.attention_weights(query)
        attention_weights = attention_raw.view(bs, num_query, self.num_groups, self.num_levels, self.num_pts)
        attention_weights = torch.softmax(attention_weights, dim=-1)
        attention_weights = attention_weights.unsqueeze(3).repeat(1, 1, 1, num_cams, 1, 1)
        attention_weights = attention_weights.view(bs, num_query, self.num_groups, self.num_levels * num_cams, self.num_pts)

        spatial_shapes = spatial_shapes.to(device)
        spatial_shapes_exp = spatial_shapes.repeat(num_cams, 1)
        offset_normalizer = torch.stack([spatial_shapes_exp[..., 1], spatial_shapes_exp[..., 0]], -1)
        offset_normalizer = offset_normalizer.view(1, 1, 1, self.num_levels * num_cams, 1, 2)

        if reference_points.dim() == 4:
            ref_xy = reference_points[..., :2].permute(1, 2, 0, 3)
        elif reference_points.dim() == 3:
            ref_xy = reference_points[..., :2].unsqueeze(2)
        else:
            raise ValueError(f"Unsupported reference_points shape {reference_points.shape}")

        if ref_xy.shape[2] == 1 and self.num_levels > 1:
            ref_xy = ref_xy.repeat(1, 1, self.num_levels, 1)
        elif ref_xy.shape[2] != self.num_levels:
            raise RuntimeError(
                f"reference_points provides {ref_xy.shape[2]} levels but head expects {self.num_levels}"
            )

        ref_xy = ref_xy.unsqueeze(2)  # (bs, num_query, 1, num_levels, 2)
        ref_xy = ref_xy.unsqueeze(4).repeat(1, 1, self.num_groups, 1, self.num_pts, 1)
        ref_xy = ref_xy.unsqueeze(3).repeat(1, 1, 1, num_cams, 1, 1, 1)
        ref_xy = ref_xy.contiguous()
        expected = bs * num_query * self.num_groups * self.num_levels * num_cams * self.num_pts * 2
        if ref_xy.numel() != expected:
            raise RuntimeError(
                f"Unexpected ref_xy numel {ref_xy.numel()} vs expected {expected}"
                f"; shape={tuple(ref_xy.shape)}, bs={bs}, num_query={num_query},"
                f" num_groups={self.num_groups}, num_levels={self.num_levels}, num_cams={num_cams}, num_pts={self.num_pts}"
            )
        ref_xy = ref_xy.view(bs, num_query, self.num_groups, self.num_levels * num_cams, self.num_pts, 2)

        sampling_locations = ref_xy + sampling_offsets / offset_normalizer

        value = value.contiguous()
        sampling_locations = sampling_locations.contiguous()
        attention_weights = attention_weights.contiguous()

        output = multi_scale_deformable_attn_pytorch(
            value,
            spatial_shapes_exp,
            sampling_locations,
            attention_weights,
        )
        output = self.output_proj(output)
        return output
