//! The JSON line written for each sample. The field names match the first (Python) scanner,
//! so both write and read the same scan files.

use serde::{Deserialize, Serialize};

/// Which lamp of a traffic light is lit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Colour {
    Red,
    Yellow,
    Green,
    #[default]
    Unlit,
}

/// One traffic light in one sample.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LightRecord {
    /// Left, top, right, bottom in pixels of the 3840x2160 frame.
    #[serde(rename = "box")]
    pub bounds: [i32; 4],

    /// YOLO confidence, rounded to 3 decimals.
    #[serde(rename = "conf")]
    pub confidence: f64,

    /// The lit lamp.
    pub colour: Colour,

    /// Where the lit pixels sit from the top (0) to the bottom (1) of the box; -1 if none.
    pub row: f64,

    /// Bright green pixels in the box.
    pub green_px: u64,

    /// Bright red, orange or yellow pixels in the box.
    pub warm_px: u64,
}

/// One sampled keyframe. A clip with no readable keyframe gets one record with `t` = -1.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleRecord {
    /// File name of the clip.
    pub clip: String,

    /// Seconds from the start of the clip, rounded to 2 decimals.
    pub t: f64,

    /// Share of scene corners that did not move since the previous sample; -1 if unknown.
    pub still: f64,

    /// Traffic lights in the upper part of the frame.
    pub lights: Vec<LightRecord>,
}
