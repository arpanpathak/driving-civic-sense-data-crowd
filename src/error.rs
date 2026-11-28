//! The one error type every part of the scanner returns.

use std::path::PathBuf;

/// Everything that can go wrong while scanning clips or finding events.
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    /// Reading a clip, a scan file or a directory failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// An OpenCV call failed (image maths, the YOLO network, writing a JPEG).
    #[error("OpenCV error: {0}")]
    OpenCv(#[from] opencv::Error),

    /// FFmpeg could not set up the HEVC decoder or the colour converter.
    #[error("FFmpeg error: {0}")]
    Ffmpeg(#[from] ffmpeg_next::Error),

    /// A line of a scan file or an events file is not the JSON we expect.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// FFmpeg was built without an HEVC decoder.
    #[error("FFmpeg has no HEVC decoder")]
    NoHevcDecoder,

    /// The YOLO network gave an output of a shape we cannot read.
    #[error("unexpected YOLO output shape {0:?}")]
    YoloOutput(Vec<i32>),

    /// A clip file name does not start with the dashcam's YYYYMMDDHHMMSS timestamp.
    #[error("clip name {0} does not start with a timestamp")]
    ClipName(String),

    /// The events file has no line with the requested number.
    #[error("{path} has no event on line {line}")]
    NoSuchEvent { path: PathBuf, line: usize },

    /// The ffmpeg program that decodes or encodes the demo video failed.
    #[error("ffmpeg exited with {0}")]
    FfmpegProgram(std::process::ExitStatus),

    /// The ffmpeg program was started without the pipe we asked for.
    #[error("ffmpeg has no {0} pipe")]
    NoPipe(&'static str),

    /// The program was started with the wrong arguments.
    #[error("usage: {0}")]
    Usage(&'static str),
}
