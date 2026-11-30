use std::path::Path;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use edgetam::{BoundingBox, MaskCropper, OsNetInt8};
use image::{DynamicImage, Rgb, RgbImage};

#[test]
fn test_mask_cropper_and_osnet_int8_cpu() {
    let mut rgb = RgbImage::new(64, 64);
    for y in 0..64 {
        for x in 0..64 {
            rgb.put_pixel(x, y, Rgb([250, 250, 250]));
        }
    }
    let dyn_img = DynamicImage::ImageRgb8(rgb);

    let mut mask = vec![0u8; 64 * 64];
    for y in 16..48 {
        for x in 16..32 {
            mask[y * 64 + x] = 255;
        }
    }

    let bbox = BoundingBox {
        x0: 16.0,
        y0: 16.0,
        x1: 48.0,
        y1: 48.0,
    };
    let (crop, fg_ratio) =
        MaskCropper::extract_masked_crop(&dyn_img, &bbox, &mask, 64, 64, 128, 256, &Device::Cpu)
            .expect("extract_masked_crop");
    assert_eq!(crop.dims(), &[1, 3, 256, 128]);
    assert!((fg_ratio - 0.5).abs() < 0.05);

    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
    let osnet = OsNetInt8::from_var_builder(vb).expect("build OsNetInt8");
    let emb = osnet.forward(&crop).expect("osnet forward");
    assert_eq!(emb.dims(), &[1, 512]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_real_osnet_weights_cuda_gpu3() {
    let device = Device::new_cuda(0).expect("CUDA device 0 (mapped via CUDA_VISIBLE_DEVICES=3)");
    let weights_path = Path::new("./models/osnet_x0_25.safetensors");
    let osnet = if weights_path.exists() {
        OsNetInt8::from_safetensors(weights_path, &device).expect("load real osnet_x0_25.safetensors")
    } else {
        OsNetInt8::from_var_builder(VarBuilder::zeros(DType::F32, &device)).expect("zero osnet")
    };

    let rgb = RgbImage::new(64, 64);
    let dyn_img = DynamicImage::ImageRgb8(rgb);
    let mask = vec![255u8; 64 * 64];
    let bbox = BoundingBox {
        x0: 0.0,
        y0: 0.0,
        x1: 64.0,
        y1: 64.0,
    };
    let (crop, _) =
        MaskCropper::extract_masked_crop(&dyn_img, &bbox, &mask, 64, 64, 128, 256, &device)
            .expect("extract_masked_crop CUDA");
    let emb = osnet.forward(&crop).expect("osnet forward CUDA");
    assert_eq!(emb.dims(), &[1, 512]);
}
