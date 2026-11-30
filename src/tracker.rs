use crate::types::VisualTrackParams;

/// Visual-only multi-frame tracker maintaining masklets and memory slots.
#[derive(Debug)]
pub struct VisualTracker {
    pub params: VisualTrackParams,
    pub frame_index: usize,
}

impl VisualTracker {
    pub fn new(params: VisualTrackParams) -> Self {
        Self {
            params,
            frame_index: 0,
        }
    }

    pub fn reset(&mut self) {
        self.frame_index = 0;
    }
}
