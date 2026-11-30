use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use edgetam::model::{EdgeTamHyperParams, EdgeTamModel};
use edgetam::{BoundingBox, Point, PvsParams, VisualTrackParams, VisualTracker};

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
        mem_out_dim: 64,
        mem_attn_layers: 2,
        mem_attn_ffn_dim: 512,
        num_maskmem: 7,
        max_obj_ptrs: 16,
        has_perceiver: true,
        perceiver_dim: 64,
        perceiver_depth: 1,
        perceiver_ff_mult: 4,
        perceiver_n_latents_1d: 32,
        perceiver_n_latents_2d: 32,
    }
}

fn run_memory_tracking_on_device(device: &Device) {
    let hp = small_hparams();
    let vb = VarBuilder::zeros(DType::F32, device);
    let model = EdgeTamModel::from_var_builder(vb, hp).expect("build model");

    let frame0 = Tensor::zeros((1, 3, 128, 128), DType::F32, device).expect("frame0");
    let feats0 = model.encode_image(&frame0).expect("encode frame0");

    let mut tracker = VisualTracker::new(VisualTrackParams {
        assoc_iou_threshold: 0.0,
        ..Default::default()
    });

    let pvs = PvsParams {
        pos_points: vec![Point { x: 64.0, y: 64.0 }],
        neg_points: vec![],
        bbox: Some(BoundingBox {
            x0: 20.0,
            y0: 20.0,
            x1: 100.0,
            y1: 100.0,
        }),
        multimask: false,
    };

    let det0 = tracker
        .add_instance(&model, &feats0, &pvs)
        .expect("add_instance");
    assert_eq!(det0.instance_id, Some(0));
    assert_eq!(tracker.masklets.len(), 1);
    assert_eq!(tracker.masklets[0].cond_slots.len(), 1);

    let frame1 = Tensor::zeros((1, 3, 128, 128), DType::F32, device).expect("frame1");
    let feats1 = model.encode_image(&frame1).expect("encode frame1");
    let res1 = tracker
        .propagate_frame(&model, &feats1)
        .expect("propagate frame1");

    assert_eq!(tracker.frame_index, 1);
    assert_eq!(res1.detections.len(), 1);
    assert_eq!(res1.detections[0].instance_id, Some(0));
    assert_eq!(res1.detections[0].mask.width, 32);
    assert_eq!(res1.detections[0].mask.height, 32);
    assert_eq!(tracker.masklets[0].non_cond_slots.len(), 1);
}

#[test]
fn test_memory_tracking_cpu() {
    run_memory_tracking_on_device(&Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
fn test_memory_tracking_cuda_gpu3() {
    let device = Device::new_cuda(0).expect("CUDA device 0 (mapped via CUDA_VISIBLE_DEVICES=3)");
    run_memory_tracking_on_device(&device);
}
