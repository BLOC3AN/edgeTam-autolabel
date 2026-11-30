use edgetam::{SlicParams, SlicSegmenter};

#[test]
fn test_slic_two_color_image() {
    let (w, h) = (64u32, 64u32);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            if x < 32 {
                rgb[idx] = 240;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 20;
            } else {
                rgb[idx] = 20;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 240;
            }
        }
    }

    let params = SlicParams {
        num_superpixels: 16,
        compactness: 20.0,
        iterations: 5,
    };
    let res = SlicSegmenter::segment_rgb(w, h, &rgb, &params).expect("slic segment_rgb");
    assert_eq!(res.width, w);
    assert_eq!(res.height, h);
    assert_eq!(res.labels.len(), (w * h) as usize);
    assert!(res.num_superpixels > 1);
    assert!(res.boundary_mask.iter().any(|&v| v == 255));
}
