//! Telling whether the car stood still between two samples.
//!
//! When the car stands still the buildings, poles and parked cars do not move, so most
//! corners in the scene stay put. When the car drives for a few seconds almost every corner
//! moves.

use opencv::core::{Mat, Point2f, Rect, Size, Vector};
use opencv::imgproc::{self, COLOR_BGR2GRAY, INTER_AREA};
use opencv::prelude::*;
use opencv::video;

use crate::error::ScanError;

/// Width of the small grey copy used to track corners.
const MOTION_WIDTH: i32 = 640;

/// Height of the small grey copy used to track corners.
const MOTION_HEIGHT: i32 = 360;

/// Share of rows kept from the top, which drops the hood and the date stamp.
const SCENE_ROWS: f64 = 0.72;

/// A corner that moved less than this many pixels counts as still.
const STILL_PIXELS: f64 = 1.5;

/// Most corners to track.
const MAX_CORNERS: i32 = 300;

/// Small grey image of the road scene, without the hood and the date stamp.
pub fn scene_gray(image: &Mat) -> Result<Mat, ScanError> {
    let mut small = Mat::default();
    let size = Size::new(MOTION_WIDTH, MOTION_HEIGHT);
    imgproc::resize(image, &mut small, size, 0.0, 0.0, INTER_AREA)?;

    let scene_rows = (f64::from(MOTION_HEIGHT) * SCENE_ROWS) as i32;
    let scene = small.roi(Rect::new(0, 0, MOTION_WIDTH, scene_rows))?;
    let mut gray = Mat::default();
    imgproc::cvt_color_def(&scene, &mut gray, COLOR_BGR2GRAY)?;

    Ok(gray)
}

/// Share of tracked corners that moved less than STILL_PIXELS between two samples.
///
/// Returns -1 when there is no previous sample or no corner to track.
pub fn still_fraction(previous: Option<&Mat>, current: &Mat) -> Result<f64, ScanError> {
    let Some(previous) = previous else {
        return Ok(-1.0);
    };

    let mut corners: Vector<Point2f> = Vector::new();
    imgproc::good_features_to_track_def(previous, &mut corners, MAX_CORNERS, 0.01, 8.0)?;

    if corners.is_empty() {
        return Ok(-1.0);
    }

    let mut moved: Vector<Point2f> = Vector::new();
    let mut status: Vector<u8> = Vector::new();
    let mut error: Vector<f32> = Vector::new();
    video::calc_optical_flow_pyr_lk_def(
        previous,
        current,
        &corners,
        &mut moved,
        &mut status,
        &mut error,
    )?;

    let still = corners
        .iter()
        .zip(moved.iter())
        .zip(status.iter())
        .filter(|((start, end), tracked)| *tracked == 1 && (*end - *start).norm() < STILL_PIXELS)
        .count();

    Ok(still as f64 / corners.len() as f64)
}
