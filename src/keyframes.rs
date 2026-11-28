//! Decoding sampled keyframes of one clip into BGR images.

use std::fs::File;
use std::path::Path;

use ffmpeg::format::Pixel;
use ffmpeg::software::scaling::{Context as Scaler, Flags};
use ffmpeg_next as ffmpeg;
use opencv::core::{CV_8UC3, Mat, Scalar};
use opencv::prelude::*;

use crate::error::ScanError;
use crate::transport_stream::{ClipStart, clip_start, keyframe_bytes};

/// The dashcam writes one clip per minute.
pub const CLIP_SECONDS: f64 = 60.0;

/// One decoded keyframe.
pub struct Keyframe {
    /// Time from the start of the clip.
    pub seconds: f64,

    /// The full 3840x2160 frame, 8-bit BGR.
    pub image: Mat,

    /// Byte offset of the keyframe in the file, used to estimate where the next one is.
    pub offset: u64,
}

/// Decode one HEVC keyframe into a BGR image, or None if FFmpeg gives no picture.
fn decode_hevc(hevc: &[u8]) -> Result<Option<Mat>, ScanError> {
    let codec = ffmpeg::decoder::find(ffmpeg::codec::Id::HEVC).ok_or(ScanError::NoHevcDecoder)?;
    let mut decoder = ffmpeg::codec::Context::new_with_codec(codec)
        .decoder()
        .video()?;
    let mut frame = ffmpeg::frame::Video::empty();

    decoder.send_packet(&ffmpeg::Packet::copy(hevc))?;
    decoder.send_eof()?;

    if decoder
        .receive_frame(&mut frame)
        .is_err()
    {
        return Ok(None);
    }

    let (width, height) = (frame.width(), frame.height());
    let mut bgr = ffmpeg::frame::Video::empty();
    Scaler::get(
        frame.format(),
        width,
        height,
        Pixel::BGR24,
        width,
        height,
        Flags::BILINEAR,
    )?
    .run(&frame, &mut bgr)?;

    let mut image =
        Mat::new_rows_cols_with_default(height as i32, width as i32, CV_8UC3, Scalar::all(0.0))?;
    let row_bytes = width as usize * 3;
    let source_rows = bgr.data(0).chunks(bgr.stride(0));

    // FFmpeg pads each row to its stride; OpenCV rows are packed.
    for (target, source) in image
        .data_bytes_mut()?
        .chunks_mut(row_bytes)
        .zip(source_rows)
    {
        target.copy_from_slice(&source[..row_bytes]);
    }

    Ok(Some(image))
}

/// Read and decode the first keyframe after an estimated byte offset.
fn read_keyframe(
    file: &mut File,
    estimate: i64,
    clip: &ClipStart,
) -> Result<Option<Keyframe>, ScanError> {
    let Some((keyframe, hevc)) = keyframe_bytes(file, estimate, clip.video_pid)? else {
        return Ok(None);
    };

    let image = decode_hevc(&hevc)?;

    Ok(image.map(|image| Keyframe {
        seconds: keyframe.pts_seconds - clip.first_pts,
        image,
        offset: keyframe.offset,
    }))
}

/// Times to sample in a clip: 0, step, 2 step, ... up to a second before its end.
fn sample_times(step: f64) -> impl Iterator<Item = f64> {
    (0..)
        .map(move |index| f64::from(index) * step)
        .take_while(|time| *time < CLIP_SECONDS - 1.0)
}

/// Keyframes sampled every `step` seconds through one clip.
///
/// The bit rate drifts within a clip, so each estimate starts from the last keyframe found
/// rather than from the start of the file.
pub fn clip_keyframes(path: &Path, step: f64) -> Result<Vec<Keyframe>, ScanError> {
    let mut file = File::open(path)?;
    let bytes_per_second = file.metadata()?.len() as f64 / CLIP_SECONDS;
    let mut keyframes: Vec<Keyframe> = Vec::new();

    let Some(clip) = clip_start(&mut file)? else {
        return Ok(keyframes);
    };

    for target in sample_times(step) {
        let (anchor_seconds, anchor_offset) = keyframes
            .last()
            .map_or((0.0, 0), |last| (last.seconds, last.offset));
        let estimate = anchor_offset as i64 + ((target - anchor_seconds) * bytes_per_second) as i64;

        if let Some(keyframe) = read_keyframe(&mut file, estimate, &clip)? {
            keyframes.push(keyframe);
        }
    }

    Ok(keyframes)
}
