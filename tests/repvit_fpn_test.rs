use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use edgetam::model::{EdgeTamHyperParams, EdgeTamModel};

#[test]
fn test_repvit_fpn_forward_shapes() {
    let device = Device::Cpu;
    let hp = EdgeTamHyperParams {
        img_size: 128,
        neck_dim: 64,
        repvit_stages: vec![2, 2, 2, 2],
        repvit_channels: vec![16, 32, 64, 128],
        repvit_se_ratio_x100: 25,
        fpn_top_down_levels: vec![2, 3],
        scalp: 1,
        ..Default::default()
    };

    let vb = VarBuilder::zeros(DType::F32, &device);
    let model = EdgeTamModel::from_var_builder(vb, hp).expect("build model");
    let input = Tensor::zeros((1, 3, 128, 128), DType::F32, &device).expect("input tensor");

    let fpn_outs = model.encode_image(&input).expect("encode_image");
    assert_eq!(fpn_outs.len(), 3);
    assert_eq!(fpn_outs[0].dims(), &[1, 64, 32, 32]);
    assert_eq!(fpn_outs[1].dims(), &[1, 64, 16, 16]);
    assert_eq!(fpn_outs[2].dims(), &[1, 64, 8, 8]);
}

#[test]
fn test_safetensors_mmap_roundtrip() {
    let tmp_path = std::env::temp_dir().join("edgetam_test_dummy.safetensors");
    let tensor_data = vec![1.5f32; 4];
    let bytes = unsafe {
        std::slice::from_raw_parts(
            tensor_data.as_ptr() as *const u8,
            std::mem::size_of_val(tensor_data.as_slice()),
        )
    };
    let tensors = std::collections::HashMap::from([(
        "dummy".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], bytes)
            .expect("tensor view"),
    )]);
    safetensors::serialize_to_file(&tensors, None, &tmp_path).expect("write safetensors");

    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[&tmp_path], DType::F32, &Device::Cpu)
            .expect("mmap safetensors")
    };
    let t = vb.get((2, 2), "dummy").expect("get dummy");
    assert_eq!(t.dims(), &[2, 2]);
    let _ = std::fs::remove_file(&tmp_path);
}

#[cfg(feature = "cuda")]
#[test]
fn test_repvit_fpn_forward_cuda_gpu3() {
    let device = Device::new_cuda(0).expect("CUDA device 0 (mapped via CUDA_VISIBLE_DEVICES=3)");
    let hp = EdgeTamHyperParams {
        img_size: 128,
        neck_dim: 64,
        repvit_stages: vec![2, 2, 2, 2],
        repvit_channels: vec![16, 32, 64, 128],
        repvit_se_ratio_x100: 25,
        fpn_top_down_levels: vec![2, 3],
        scalp: 1,
        ..Default::default()
    };

    let vb = VarBuilder::zeros(DType::F32, &device);
    let model = EdgeTamModel::from_var_builder(vb, hp).expect("build model on CUDA");
    let input = Tensor::zeros((1, 3, 128, 128), DType::F32, &device).expect("CUDA input tensor");

    let fpn_outs = model.encode_image(&input).expect("encode_image on CUDA");
    assert_eq!(fpn_outs.len(), 3);
    assert_eq!(fpn_outs[0].dims(), &[1, 64, 32, 32]);
    assert_eq!(fpn_outs[1].dims(), &[1, 64, 16, 16]);
    assert_eq!(fpn_outs[2].dims(), &[1, 64, 8, 8]);
}
