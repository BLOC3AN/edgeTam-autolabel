use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use edgetam::model::{EdgeTamHyperParams, EdgeTamModel};
use edgetam::{BoundingBox, Point, PvsParams};

fn small_hparams() -> EdgeTamHyperParams {
    EdgeTamHyperParams {
        img_size: 128,
        neck_dim: 256,
        repvit_stages: vec![2, 2, 2, 2],
        repvit_channels: vec![16, 32, 64, 128],
        repvit_se_ratio_x100: 25,
        fpn_top_down_levels: vec![2, 3],
        scalp: 1,
        sam_embed_dim: 256,
        sam_dec_depth: 2,
        sam_n_multimask: 3,
        sam_iou_head_depth: 3,
        sam_mlp_dim: 512,
        pred_obj_scores: true,
        ..Default::default()
    }
}

fn run_pvs_pipeline_on_device(device: &Device) {
    let hp = small_hparams();
    let vb = VarBuilder::zeros(DType::F32, device);
    let model = EdgeTamModel::from_var_builder(vb, hp).expect("build model");

    let input = Tensor::zeros((1, 3, 128, 128), DType::F32, device).expect("input tensor");
    let fpn_feats = model.encode_image(&input).expect("encode_image");

    let params = PvsParams {
        pos_points: vec![Point { x: 64.0, y: 64.0 }],
        neg_points: vec![],
        bbox: Some(BoundingBox {
            x0: 20.0,
            y0: 20.0,
            x1: 100.0,
            y1: 100.0,
        }),
        multimask: true,
    };

    let out = model.segment_pvs(&fpn_feats, &params).expect("segment_pvs");
    assert_eq!(out.masks.dims(), &[1, 4, 32, 32]);
    assert_eq!(out.iou_pred.dims(), &[1, 4]);
    assert_eq!(out.obj_score.dims(), &[1, 1]);
    assert_eq!(out.sam_token.dims(), &[1, 256]);
}

#[test]
fn test_pvs_pipeline_cpu() {
    run_pvs_pipeline_on_device(&Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
fn test_pvs_pipeline_cuda_gpu3() {
    let device = Device::new_cuda(0).expect("CUDA device 0 (mapped via CUDA_VISIBLE_DEVICES=3)");
    run_pvs_pipeline_on_device(&device);
}
