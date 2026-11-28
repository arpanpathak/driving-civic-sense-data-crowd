//! Draw a contact sheet of one event: a tile every two seconds of the stop, each with a
//! zoomed crop of the signals under the whole frame.
//!
//! Usage: event_sheet VIDEO_DIR EVENTS.jsonl LINE_NUMBER OUT.jpg

use std::fs;
use std::path::{Path, PathBuf};

use chrono::{NaiveDateTime, TimeDelta};
use ffmpeg_next as ffmpeg;
use opencv::core::{self, Mat, Point, Rect, Scalar, Size, Vector};
use opencv::imgcodecs::{self, IMWRITE_JPEG_QUALITY};
use opencv::imgproc::{self, FONT_HERSHEY_SIMPLEX, INTER_AREA, LINE_8};
use opencv::prelude::*;
use serde::Deserialize;
use traffic_light_scan::error::ScanError;
use traffic_light_scan::events::clip_start_time;
use traffic_light_scan::keyframes::clip_keyframes;

const USAGE: &str = "event_sheet VIDEO_DIR EVENTS.jsonl LINE_NUMBER OUT.jpg";
const TILE_WIDTH: i32 = 640;
const TILE_HEIGHT: i32 = 360;
const TILES_PER_ROW: usize = 5;

/// Width of the 4K area around the signal head shown under each tile.
const ZOOM_WIDTH: i32 = 480;

/// Height of the 4K area around the signal head shown under each tile.
const ZOOM_HEIGHT: i32 = 270;
const SECONDS_BETWEEN_TILES: f64 = 2.0;

/// Seconds shown before the stop starts, and twice that after the light turns red.
const MARGIN_SECONDS: i64 = 6;

/// The parts of an event line this program needs.
#[derive(Deserialize)]
struct Event {
    stop_start: String,
    red_at: String,
    clips: Vec<String>,
    head: [f64; 2],
}

/// A small copy of the frame with its time written on it, over a zoom of the signal head.
fn tile(image: &Mat, label: &str, [head_x, head_y]: [f64; 2]) -> Result<Mat, ScanError> {
    let size = Size::new(TILE_WIDTH, TILE_HEIGHT);
    let mut small = Mat::default();
    imgproc::resize(image, &mut small, size, 0.0, 0.0, INTER_AREA)?;
    let yellow = Scalar::new(0.0, 255.0, 255.0, 0.0);
    imgproc::put_text(
        &mut small,
        label,
        Point::new(10, 34),
        FONT_HERSHEY_SIMPLEX,
        1.0,
        yellow,
        2,
        LINE_8,
        false,
    )?;

    // The signal head is a few dozen pixels in the 4K frame, so zoom on the area around it.
    let (width, height) = (image.cols(), image.rows());
    let left = (head_x as i32 - ZOOM_WIDTH / 2).clamp(0, width - ZOOM_WIDTH);
    let top = (head_y as i32 - ZOOM_HEIGHT / 2).clamp(0, height - ZOOM_HEIGHT);
    let signals = Rect::new(left, top, ZOOM_WIDTH, ZOOM_HEIGHT);
    let mut zoom = Mat::default();
    imgproc::resize(&image.roi(signals)?, &mut zoom, size, 0.0, 0.0, INTER_AREA)?;

    let mut stacked = Mat::default();
    core::vconcat(&Vector::<Mat>::from_iter([small, zoom]), &mut stacked)?;

    Ok(stacked)
}

/// Tiles for every keyframe of the event's clips between `first` and `last`.
fn tiles(
    video_dir: &Path,
    event: &Event,
    first: NaiveDateTime,
    last: NaiveDateTime,
) -> Result<Vec<Mat>, ScanError> {
    let mut frames = Vec::new();

    for clip in &event.clips {
        let start = clip_start_time(clip)?;
        let keyframes = clip_keyframes(&video_dir.join(clip), SECONDS_BETWEEN_TILES)?;
        frames.extend(keyframes.into_iter().map(|keyframe| {
            (
                start + TimeDelta::milliseconds((keyframe.seconds * 1000.0) as i64),
                keyframe.image,
            )
        }));
    }

    // Recordings can overlap, so put the frames of all clips in time order.
    frames.sort_by_key(|(time, _)| *time);

    frames
        .iter()
        .filter(|(time, _)| (first..=last).contains(time))
        .map(|(time, image)| tile(image, &time.format("%H:%M:%S").to_string(), event.head))
        .collect()
}

/// Lay tiles out in rows of TILES_PER_ROW, filling the last row with black.
fn sheet(mut tiles: Vec<Mat>) -> Result<Mat, ScanError> {
    let blank = Mat::zeros(TILE_HEIGHT * 2, TILE_WIDTH, core::CV_8UC3)?.to_mat()?;
    let missing = (TILES_PER_ROW - tiles.len() % TILES_PER_ROW) % TILES_PER_ROW;
    tiles.extend(std::iter::repeat_n(blank, missing));

    let mut rows: Vector<Mat> = Vector::new();

    for row_tiles in tiles.chunks(TILES_PER_ROW) {
        let mut row = Mat::default();
        core::hconcat(
            &Vector::<Mat>::from_iter(row_tiles.iter().cloned()),
            &mut row,
        )?;
        rows.push(row);
    }

    let mut sheet = Mat::default();
    core::vconcat(&rows, &mut sheet)?;

    Ok(sheet)
}

fn main() -> Result<(), ScanError> {
    let arguments: Vec<String> = std::env::args().collect();

    let [_, video_dir, events_path, line, output] = arguments.as_slice() else {
        return Err(ScanError::Usage(USAGE));
    };

    let line: usize = line
        .parse()
        .map_err(|_| ScanError::Usage(USAGE))?;
    let events = fs::read_to_string(events_path)?;
    let no_such_event = || ScanError::NoSuchEvent {
        path: PathBuf::from(events_path),
        line,
    };
    let event: Event = serde_json::from_str(
        events
            .lines()
            .nth(line)
            .ok_or_else(no_such_event)?,
    )?;

    let parse = |text: &str| NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S");
    let first =
        parse(&event.stop_start).map_err(|_| no_such_event())? - TimeDelta::seconds(MARGIN_SECONDS);
    let last =
        parse(&event.red_at).map_err(|_| no_such_event())? + TimeDelta::seconds(2 * MARGIN_SECONDS);

    ffmpeg::init()?;
    ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Error);
    let tiles = tiles(Path::new(video_dir), &event, first, last)?;
    let count = tiles.len();

    let quality = Vector::<i32>::from_iter([IMWRITE_JPEG_QUALITY, 80]);
    imgcodecs::imwrite(output, &sheet(tiles)?, &quality)?;
    println!("{output}: {count} tiles");

    Ok(())
}
