use candle_core::{Device, Tensor};
use edgetam::{BoundingBox, FindSimilarParams, SimilarFinder};

#[test]
fn test_find_similar_detects_matching_object() {
    let (d, h, w) = (4usize, 32usize, 32usize);
    let mut data = vec![0.0f32; d * h * w];

    // Background: channel 3 = 1.0
    for y in 0..h {
        for x in 0..w {
            data[3 * h * w + y * w + x] = 1.0;
        }
    }

    // Object 1 (exemplar) around (4..10, 4..10) and Object 2 (similar) around (20..26, 20..26): channel 0 = 1.0
    for &(x0, y0) in &[(4usize, 4usize), (20usize, 20usize)] {
        for y in y0..(y0 + 6) {
            for x in x0..(x0 + 6) {
                data[0 * h * w + y * w + x] = 1.0;
                data[3 * h * w + y * w + x] = 0.0;
            }
        }
    }

    let feat = Tensor::from_vec(data, (1, d, h, w), &Device::Cpu).expect("feat tensor");
    // img_size = 128 => scale = 4x (grid 4..10 -> px 16..40)
    let params = FindSimilarParams::with_exemplar(BoundingBox {
        x0: 16.0,
        y0: 16.0,
        x1: 40.0,
        y1: 40.0,
    });

    let cands = SimilarFinder::find_candidates(&feat, 128, &params).expect("find_candidates");
    assert_eq!(cands.len(), 1, "should find exactly the second matching object");
    assert!(cands[0].cosine_score > 0.85);
    assert!(cands[0].bbox.x0 >= 75.0 && cands[0].bbox.x1 <= 110.0);
}
