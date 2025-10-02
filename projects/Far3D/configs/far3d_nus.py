_base_ = [
    "../../../autoware_ml/configs/detection3d/default_runtime.py",
]

custom_imports = dict(
    imports=["projects.Far3D.far_3d"],
    allow_failed_imports=False,
)

default_scope = "mmdet3d"

model_wrapper_cfg = dict(
    type="MMDistributedDataParallel",
    broadcast_buffers=False,
    find_unused_parameters=False,
    static_graph=True,
)

backbone_norm_cfg = dict(type="LN", requires_grad=True)
sync_bn = "torch"
data_root = "data/nuscenes/"
data_prefix = dict(
    pts="samples/LIDAR_TOP",
    CAM_FRONT="samples/CAM_FRONT",
    CAM_FRONT_LEFT="samples/CAM_FRONT_LEFT",
    CAM_FRONT_RIGHT="samples/CAM_FRONT_RIGHT",
    CAM_BACK="samples/CAM_BACK",
    CAM_BACK_RIGHT="samples/CAM_BACK_RIGHT",
    CAM_BACK_LEFT="samples/CAM_BACK_LEFT",
    sweeps="sweeps/LIDAR_TOP",
)

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
voxel_size = [0.2, 0.2, 8]
img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[57.375, 57.120, 58.395], to_rgb=False)

class_names = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]
metainfo = dict(classes=class_names)

num_epochs = 24
batch_size = 1
val_interval = 5

# Debug controls -------------------------------------------------------------
use_debug_subset = True
debug_train_length = 128  # quick repro subset size for training
debug_val_length = 32     # quick repro subset size for validation
debug_max_epochs = 2
num_cameras = 6
queue_length = 1
num_frame_losses = 1
collect_keys = [
    "lidar2img",
    "intrinsics",
    "extrinsics",
    "timestamp",
    "img_timestamp",
    "ego_pose",
    "ego_pose_inv",
]

input_modality = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=True)
depthnet_config = dict(type=0, hidden_dim=256, num_depth_bins=50, depth_min=1e-1, depth_max=110, stride=8)

model = dict(
    type="Far3D",
    use_grid_mask=True,
    stride=[8, 16, 32, 64],
    position_level=[0, 1, 2, 3],
    img_backbone=dict(
        type="mmdet.VoVNet",
        spec_name="V-99-eSE",
        norm_eval=True,
        frozen_stages=-1,
        input_ch=3,
        out_features=("stage2", "stage3", "stage4", "stage5"),
    ),
    img_neck=dict(
        type="mmdet.FPN",
        start_level=1,
        add_extra_convs="on_output",
        relu_before_extra_convs=True,
        in_channels=[256, 512, 768, 1024],
        out_channels=256,
        num_outs=4,
    ),
    img_roi_head=dict(
        type="YOLOXHeadCustom",
        num_classes=len(class_names),
        in_channels=256,
        strides=[8, 16, 32, 64],
        pred_with_depth=True,
        depthnet_config=depthnet_config,
        reg_depth_level="p3",
        pred_depth_var=False,
        sample_with_score=True,
        threshold_score=0.1,
        topk_proposal=None,
        return_context_feat=True,
        train_cfg=dict(
            assigner=dict(
                type="SimOTAAssignerCompat",
                center_radius=2.5,
                iou_calculator=dict(type="mmdet.BboxOverlaps2D"),
            )
        ),
        test_cfg=dict(score_thr=0.01, nms=dict(type="mmdet.nms", iou_threshold=0.65)),
        loss_depth2d=dict(type="mmdet.L1Loss", loss_weight=1.0),
    ),
    pts_bbox_head=dict(
        type="FarHead",
        num_classes=len(class_names),
        in_channels=256,
        num_query=644,
        memory_len=1024,
        topk_proposals=256,
        num_propagated=256,
        scalar=10,
        noise_scale=1.0,
        dn_weight=1.0,
        split=0.75,
        offset=0.5,
        offset_p=0.0,
        num_smp_per_gt=3,
        with_dn=True,
        with_ego_pos=True,
        add_query_from_2d=True,
        pred_box_var=False,
        depthnet_config=depthnet_config,
        train_use_gt_depth=True,
        add_multi_depth_proposal=True,
        multi_depth_config=dict(topk=1, range_min=30),
        return_bbox2d_scores=True,
        return_context_feat=True,
        code_size=10,
        code_weights=[2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        transformer=dict(
            type="Detr3DTransformer",
            decoder=dict(
                type="Detr3DTransformerDecoder",
                embed_dims=256,
                num_layers=6,
                transformerlayers=dict(
                    type="Detr3DTemporalDecoderLayer",
                    batch_first=True,
                    embed_dims=256,
                    attn_cfgs=[
                        dict(type="MultiheadAttention", embed_dims=256, num_heads=8, dropout=0.1),
                        dict(
                            type="DeformableFeatureAggregationCuda",
                            embed_dims=256,
                            num_groups=8,
                            num_levels=4,
                            num_cams=num_cameras,
                            dropout=0.1,
                            num_pts=13,
                            bias=2.0,
                        ),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    with_cp=False,
                    operation_order=("self_attn", "norm", "cross_attn", "norm", "ffn", "norm"),
                ),
            ),
        ),
        bbox_coder=dict(
            type="NMSFreeCoder",
            post_center_range=point_cloud_range,
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            num_classes=len(class_names),
        ),
        assigner=dict(
            type="HungarianAssigner3D",
            cls_cost=dict(type="FocalLossCostAssigner", weight=2.0),
            reg_cost=dict(type="BBox3DL1CostAssigner", weight=0.25),
            iou_cost=dict(type="IoUCostAssigner", weight=0.0),
            pc_range=point_cloud_range,
        ),
        train_cfg=dict(
            assigner=dict(
                type="HungarianAssigner3D",
                cls_cost=dict(type="FocalLossCostAssigner", weight=2.0),
                reg_cost=dict(type="BBox3DL1CostAssigner", weight=0.25),
                iou_cost=dict(type="IoUCostAssigner", weight=0.0),
                pc_range=point_cloud_range,
            )
        ),
        loss_cls=dict(type="mmdet.FocalLoss", use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=2.0),
        loss_bbox=dict(type="mmdet.L1Loss", loss_weight=0.25),
        loss_iou=dict(type="mmdet.GIoULoss", loss_weight=0.0),
    ),
    train_cfg=dict(
        pts=dict(
            grid_size=[512, 512, 1],
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            out_size_factor=4,
        )
    ),
)

file_client_args = dict(backend="disk")

ida_aug_conf = dict(
    resize_lim=(0.47, 0.625),
    final_dim=(320, 800),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    H=900,
    W=1600,
    rand_flip=True,
)

train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ObjectRangeFilter", point_cloud_range=point_cloud_range),
    dict(type="ObjectNameFilter", classes=class_names),
    dict(type="ResizeCropFlipRotImage", data_aug_conf=ida_aug_conf, training=True),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="AV2DownsampleQuantizeInstanceDepthmap", downsample=depthnet_config["stride"], depth_config=depthnet_config),
    dict(type="PETRFormatBundle3D", class_names=class_names, collect_keys=collect_keys + ["prev_exists"]),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ResizeCropFlipRotImage", data_aug_conf=ida_aug_conf, training=False),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PETRFormatBundle3D", class_names=class_names, collect_keys=collect_keys + ["img"]),
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="GroupStreamingSampler", shuffle=True, batch_size=batch_size, trim_sequences=True),
    dataset=dict(
        type="CustomNuScenesDataset",
        data_root=data_root,
        ann_file="nuscenes_infos_train.pkl",
        pipeline=train_pipeline,
        metainfo=metainfo,
        class_names=class_names,
        modality=input_modality,
        collect_keys=collect_keys + ["img", "prev_exists", "img_metas"],
        seq_mode=True,
        random_length=0,
        seq_split_num=2,
        queue_length=queue_length,
        num_frame_losses=num_frame_losses,
        camera_order=None,
        data_prefix=data_prefix,
        box_type_3d="LiDAR",
        filter_empty_gt=False,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type="GroupStreamingSampler", shuffle=False, batch_size=1),
    dataset=dict(
        type="CustomNuScenesDataset",
        test_mode=True,
        data_root=data_root,
        ann_file="nuscenes_infos_val.pkl",
        pipeline=test_pipeline,
        metainfo=metainfo,
        class_names=class_names,
        modality=input_modality,
        seq_mode=True,
        random_length=0,
        seq_split_num=1,
        queue_length=1,
        camera_order=None,
        data_prefix=data_prefix,
        box_type_3d="LiDAR",
        filter_empty_gt=False,
        collect_keys=collect_keys + ["img"],
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type="NuScenesMetric",
    data_root=data_root,
    ann_file=data_root + "nuscenes_infos_val.pkl",
    metric="bbox",
)
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=num_epochs, val_interval=val_interval)
val_cfg = dict()
test_cfg = dict()

lr = 2e-4
optimizer = dict(type="AdamW", lr=lr, weight_decay=0.01)
optim_wrapper = dict(
    type="NoCacheAmpOptimWrapper",
    optimizer=optimizer,
    paramwise_cfg=dict(custom_keys=dict(img_backbone=dict(lr_mult=0.1))),
    loss_scale="dynamic",
    clip_grad=dict(max_norm=35, norm_type=2),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=1.0 / 3, by_epoch=False, begin=0, end=500),
    dict(type="CosineAnnealingLR", by_epoch=True, eta_min=lr * 1e-3),
]

default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=2, max_keep_ckpts=10),
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
)

custom_hooks = [dict(type="UseGtDepthHook", stop_gt_depth_iter=22000)]

load_from = "./ckpts/fcos3d_vovnet_imgbackbone-remapped.pth" 
resume = False

if use_debug_subset:
    train_dataloader["dataset"]["ann_file"] = "nuscenes_infos_val.pkl"
    train_dataloader["dataset"]["indices"] = list(range(debug_train_length))
    val_dataloader["dataset"]["indices"] = list(range(debug_val_length))
    train_cfg["max_epochs"] = debug_max_epochs
    train_cfg["val_interval"] = 1
    default_hooks["logger"]["interval"] = 10
    val_evaluator["format_only"] = True
    val_evaluator["jsonfile_prefix"] = "./work_dirs/far3d_debug"
