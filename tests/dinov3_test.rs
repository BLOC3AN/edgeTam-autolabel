use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use edgetam::{DinoV3Config, DinoV3VitS16};

#[test]
fn test_dinov3_vits16_cpu_shapes() {
    let device = Device::Cpu;
    let cfg = DinoV3Config {
        num_layers: 2,
        ..DinoV3Config::default()
    };
    let vb = VarBuilder::zeros(DType::F32, &device);
    let model = DinoV3VitS16::from_vb(cfg, vb, &device).expect("build DINOv3 on CPU");

    let img = Tensor::randn(0.0f32, 1.0, (1, 3, 64, 64), &device).expect("input tensor");
    let out = model.forward_patch_map(&img).expect("forward_patch_map");
    assert_eq!(out.dims(), &[1, 384, 4, 4]);
    let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));
}

#[cfg(feature = "cuda")]
#[test]
fn test_dinov3_vits16_real_weights_cuda_gpu3() {
    let weights_path = Path::new("./models/dinov3_vits16.safetensors");
    if !weights_path.exists() {
        eprintln!("Skipping real DINOv3 CUDA test: {:?} not found", weights_path);
        return;
    }

    let device = Device::new_cuda(0).expect("CUDA device 0 (mapped via CUDA_VISIBLE_DEVICES=3)");
    let model = DinoV3VitS16::load(weights_path, &device).expect("load real DINOv3 weights");

    let img = Tensor::randn(0.0f32, 1.0, (1, 3, 640, 640), &device).expect("640x640 input");
    let t0 = std::time::Instant::now();
    let out = model.forward_patch_map(&img).expect("forward 640x640 on CUDA");
    let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(out.dims(), &[1, 384, 40, 40]);
    assert!(vals.iter().all(|v| v.is_finite()), "DINOv3 output has NaN/Inf");
    let l2: f32 = vals.iter().map(|&v| v * v).sum::<f32>().sqrt();
    assert!(l2 > 1.0, "DINOv3 output appears degenerate (l2={l2})");
    eprintln!("DINOv3 ViT-S/16 640x640 CUDA forward: {:.2} ms, l2={:.2}", elapsed_ms, l2);
}
