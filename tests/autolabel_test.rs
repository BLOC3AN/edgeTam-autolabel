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
