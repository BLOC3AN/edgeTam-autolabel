use candle_core::{Device, Tensor};
use edgetam::{AutoLabelParams, BoundingBox, OneShotAutoLabeler};

#[test]
fn test_mask_mapped_fpn_proto_ignores_background() {
    let (d, h, w) = (4usize, 4usize, 4usize);
    let mut nr = vec![0.0f32; h * w * d];
    for gy in 0..h {
        for gx in 0..w {
            let off = (gy * w + gx) * d;
            if gx < 2 && gy < 2 {
                nr[off] = 1.0; // foreground region
            } else {
                nr[off + 3] = 1.0; // background region
            }
        }
    }

    // Mask only covers top-left quadrant (4x4 mask -> 2x2 FPN)
    let mut mask = vec![0u8; 4 * 4];
    for my in 0..2 {
        for mx in 0..2 {
            mask[my * 4 + mx] = 255;
        }
    }

    let proto = OneShotAutoLabeler::mask_mapped_fpn_proto(&nr, d, h, w, &mask, 4, 4, None);
    assert!((proto[0] - 1.0).abs() < 1e-5);
    assert!(proto[3].abs() < 1e-5);

    let al = OneShotAutoLabeler::new(AutoLabelParams::default());
    assert_eq!(al.gallery.len(), 0);
    let _ = Tensor::zeros((1, 4, 4, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    let _ = BoundingBox::default();
}

#[test]
fn test_session_manager_ttl_cleanup() {
    use edgetam::{AutoLabelSession, AutoLabelSessionManager};
    use std::time::Duration;

    let mut mgr = AutoLabelSessionManager::new();
    mgr.sessions.insert("s1".into(), AutoLabelSession::new());
    mgr.sessions.insert("s2".into(), AutoLabelSession::new());
    assert_eq!(mgr.sessions.len(), 2);

    assert!(mgr.remove_session("s1"));
    assert_eq!(mgr.sessions.len(), 1);

    // Non-zero TTL should keep fresh session
    assert_eq!(mgr.cleanup_expired(Duration::from_secs(60)), 0);
    assert_eq!(mgr.sessions.len(), 1);
}

#[test]
fn test_bg_prototype_bank_separates_multimodal_bg_and_protects_duplicate_fg() {
    // 8x8 grid with 4-dim orthogonal features:
    // - dim 0: foreground object (at [0..2, 0..2] AND a duplicate unboxed copy at [6..8, 6..8])
    // - dim 1: background material A (e.g., black plastic)
    // - dim 2: background material B (e.g., aluminum rail)
    let (d, h, w) = (4usize, 8usize, 8usize);
    let mut nr = vec![0.0f32; h * w * d];
    for gy in 0..h {
        for gx in 0..w {
            let off = (gy * w + gx) * d;
            if (gx < 2 && gy < 2) || (gx >= 6 && gy >= 6) {
                nr[off] = 1.0; // fg + duplicate fg outside box
            } else if gx < 4 {
                nr[off + 1] = 1.0; // bg material A
            } else {
                nr[off + 2] = 1.0; // bg material B
            }
        }
    }

    let mut mask = vec![0u8; 8 * 8];
    for my in 0..2 {
        for mx in 0..2 {
            mask[my * 8 + mx] = 255;
        }
    }
    let fg_box = BoundingBox {
        x0: 0.0,
        y0: 0.0,
        x1: 0.25,
        y1: 0.25,
    };
    let proto_fg = vec![1.0, 0.0, 0.0, 0.0];

    let bg_protos = OneShotAutoLabeler::extract_bg_prototypes(
        &nr, d, h, w, &mask, 8, 8, &fg_box, &proto_fg, 4, 0.72,
    );
    assert!(!bg_protos.is_empty());

    // Both background materials should have high s_bg (~1.0), while foreground should have low s_bg (~0.0)
    let s_bg_mat_a = OneShotAutoLabeler::max_bg_cosine(&[0.0, 1.0, 0.0, 0.0], &bg_protos);
    let s_bg_mat_b = OneShotAutoLabeler::max_bg_cosine(&[0.0, 0.0, 1.0, 0.0], &bg_protos);
    let s_bg_fg = OneShotAutoLabeler::max_bg_cosine(&proto_fg, &bg_protos);
    assert!(s_bg_mat_a > 0.95, "bg material A should be captured: {s_bg_mat_a}");
    assert!(s_bg_mat_b > 0.95, "bg material B should be captured: {s_bg_mat_b}");
    assert!(s_bg_fg < 0.05, "duplicate fg outside box must not leak into bg bank: {s_bg_fg}");
}

#[test]
fn test_sahi_tiles_cover_full_image_with_overlap() {
    use edgetam::AutoLabelSessionManager;

    let tiles = AutoLabelSessionManager::compute_sahi_tiles(1920, 1080, 2, 134.0 * 1.35, 175.0 * 1.35);
    assert_eq!(tiles.len(), 4);

    // Top-left and top-right must cover [0, 1920] with overlap >= 180px
    let (x0_l, _, tw_l, _) = tiles[0];
    let (x0_r, _, tw_r, _) = tiles[1];
    assert_eq!(x0_l, 0);
    assert_eq!(x0_r + tw_r, 1920);
    let overlap_x = (x0_l + tw_l).saturating_sub(x0_r);
    assert!(overlap_x >= 180, "expected x overlap >= 180, got {overlap_x}");

    // Top and bottom must cover [0, 1080] with overlap >= 200px
    let (_, y0_t, _, th_t) = tiles[0];
    let (_, y0_b, _, th_b) = tiles[2];
    assert_eq!(y0_t, 0);
    assert_eq!(y0_b + th_b, 1080);
    let overlap_y = (y0_t + th_t).saturating_sub(y0_b);
    assert!(overlap_y >= 200, "expected y overlap >= 200, got {overlap_y}");
}

#[test]
fn test_slic_snap_proposals_tightens_to_colored_object() {
    use image::{DynamicImage, Rgb, RgbImage};

    let (w, h) = (160u32, 160u32);
    let mut img = RgbImage::from_pixel(w, h, Rgb([15, 15, 15]));
    for y in 50..100 {
        for x in 50..100 {
            img.put_pixel(x, y, Rgb([230, 30, 30]));
        }
    }
    let dyn_img = DynamicImage::ImageRgb8(img);

    // 10x10 heatmap where [3..7, 3..7] (48..112px) is hot
    let (gw, gh) = (10usize, 10usize);
    let mut heat = vec![0.0f32; gw * gh];
    for gy in 3..7 {
        for gx in 3..7 {
            heat[gy * gw + gx] = 0.9;
        }
    }

    let coarse = vec![(
        BoundingBox {
            x0: 36.0,
            y0: 36.0,
            x1: 116.0,
            y1: 116.0,
        },
        0.9,
    )];
    let snapped = OneShotAutoLabeler::slic_snap_proposals(&dyn_img, &heat, gw, gh, coarse, 64);
    assert_eq!(snapped.len(), 1);
    let b = snapped[0].0;
    assert!(b.x1 > b.x0 && b.y1 > b.y0);
    // Must stay within padded proposal window and cover the red square [50..100]
    assert!(b.x0 >= 28.0 && b.x1 <= 124.0, "snapped x out of bounds: {b:?}");
    assert!(b.x0 <= 55.0 && b.x1 >= 95.0, "snapped box missed red square: {b:?}");
}

#[test]
fn test_bilateral_meanshift_merges_occluded_separates_distinct_and_prunes_noise() {
    // 20x20 feature grid (d = 4):
    // - Object 1 (occluded across x=4): two halves [2..4, 2..5] and [5..7, 2..5] sharing feature dim 0
    // - Object 2: separate object at [14..17, 14..17] with feature dim 1
    // - Isolated single-cell noise at (18, 2) with heat=0.6
    let (d, h, w) = (4usize, 20usize, 20usize);
    let mut nr = vec![0.0f32; h * w * d];
    let mut heat = vec![0.0f32; h * w];

    for y in 2..5 {
        for x in [2usize, 3, 5, 6] {
            let idx = y * w + x;
            nr[idx * d] = 1.0;
            heat[idx] = 0.9;
        }
    }
    for y in 14..17 {
        for x in 14..17 {
            let idx = y * w + x;
            nr[idx * d + 1] = 1.0;
            heat[idx] = 0.85;
        }
    }
    // Single-cell isolated noise
    let noise_idx = 2 * w + 18;
    nr[noise_idx * d] = 1.0;
    heat[noise_idx] = 0.6;

    let clusters = OneShotAutoLabeler::bilateral_meanshift_clusters(
        &nr, &heat, d, h, w, 0.9, 0.25, 0.20, 0.50, 3,
    );
    assert_eq!(clusters.len(), 2, "expected 2 clusters (occluded obj merged + obj 2, noise pruned), got {}", clusters.len());
    let total_cells: usize = clusters.iter().map(|c| c.len()).sum();
    assert_eq!(total_cells, 12 + 9, "expected all 12 cells of obj1 + 9 cells of obj2");
}
