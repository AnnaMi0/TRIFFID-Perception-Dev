# SegFormer-MiT-B4 config for the TRIFFID UAV ground-cover semantic
# segmentation backend: background + building / tree / pavement / road.
#
# Self-contained on purpose — it does not inherit from mmsegmentation's
# `configs/_base_/...` tree, so it works from a bare `pip install
# mmsegmentation` without also vendoring/checking out the model-zoo repo.
# The architecture numbers below (embed_dims / num_layers / num_heads /
# in_channels) are the standard MiT-B4 values used by mmsegmentation's own
# `configs/segformer/segformer_mit-b4_*.py`; only `classes` and the data
# pipeline are TRIFFID-specific.
#
# Class order: this must match the order the checkpoint was fine-tuned
# with. UAVPipeline prefers class names carried by the checkpoint itself
# (either the standard mmseg Runner `dataset_meta['classes']`, or a
# top-level `classes` key — the format TRIFFID's own fine-tuning script
# saves) when present, and only falls back to the `classes` tuple below for
# bare checkpoints that lack both — if detections come out mislabeled, pass
# `--seg-classes` to override rather than editing this file.

default_scope = 'mmseg'
norm_cfg = dict(type='SyncBN', requires_grad=True)

classes = ('background', 'building', 'tree', 'pavement', 'road')
num_classes = len(classes)

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32,
)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='MixVisionTransformer',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 8, 27, 3],      # MiT-B4
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
    ),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# Only a `test_pipeline` is needed — this config is for inference
# (`mmseg.apis.init_model` / `inference_model`) via UAVPipeline, not
# training. `inference_model` swaps `LoadImageFromFile` for
# `LoadImageFromNDArray` automatically when fed a decoded frame (as the
# UAV pipeline does), so this pipeline works for both a path and an
# in-memory `cv2.VideoCapture` frame.
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 1024), keep_ratio=True),
    dict(type='PackSegInputs'),
]
