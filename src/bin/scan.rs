//! Scan dashcam clips for traffic-light colours and whether the car is standing still.
//!
//! Writes one JSON line per sampled keyframe. A thread reads and decodes clips from the SD
//! card while the main thread runs YOLO and the motion check on the GPU. A restart skips
//! clips that the output file already holds, so an interrupted scan continues where it
//! stopped.
//!
//! Usage: scan VIDEO_DIR OUT.jsonl [SECONDS_BETWEEN_SAMPLES]

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use ffmpeg_next as ffmpeg;
use opencv::core::Mat;
use traffic_light_scan::error::ScanError;
use traffic_light_scan::keyframes::{Keyframe, clip_keyframes};
use traffic_light_scan::lights::Detector;
use traffic_light_scan::motion::{scene_gray, still_fraction};
use traffic_light_scan::record::SampleRecord;

const USAGE: &str = "scan VIDEO_DIR OUT.jsonl [SECONDS_BETWEEN_SAMPLES]";

/// The YOLO11n network exported for a 1920x1088 input.
const WEIGHTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/weights/yolo11n_1088x1920.onnx"
);

/// Clips read ahead of the GPU.
const READ_AHEAD: usize = 4;

/// A clip read from the card: its path and its keyframes, or why reading failed.
type ReadClip = (PathBuf, Result<Vec<Keyframe>, ScanError>);

/// Clips that an earlier, interrupted run already wrote.
fn already_scanned(output: &Path) -> Result<HashSet<String>, ScanError> {
    let mut done = HashSet::new();

    if !output.exists() {
        return Ok(done);
    }

    for line in BufReader::new(File::open(output)?).lines() {
        let record: SampleRecord = serde_json::from_str(&line?)?;
        done.insert(record.clip);
    }

    Ok(done)
}

/// The `.ts` clips in a directory that are not done yet, in name (and so time) order.
fn clips_to_scan(video_dir: &Path, done: &HashSet<String>) -> Result<Vec<PathBuf>, ScanError> {
    let mut paths = Vec::new();

    for entry in fs::read_dir(video_dir)? {
        let name = entry?
            .file_name()
            .to_string_lossy()
            .into_owned();

        if name.ends_with(".ts") && !done.contains(&name) {
            paths.push(video_dir.join(name));
        }
    }

    paths.sort();

    Ok(paths)
}

/// Read clips from the SD card on another thread while the GPU works.
fn start_reader(paths: Vec<PathBuf>, step: f64) -> Receiver<ReadClip> {
    let (sender, receiver) = mpsc::sync_channel(READ_AHEAD);

    // The thread stops early if the main thread has gone away and the send fails.
    thread::spawn(move || {
        paths
            .into_iter()
            .map(|path| {
                let keyframes = clip_keyframes(&path, step);
                (path, keyframes)
            })
            .try_for_each(|clip| sender.send(clip))
    });

    receiver
}

/// One record per sample of a clip.
///
/// A clip with no samples still gets one placeholder record, so a restart skips it.
fn clip_records(
    detector: &mut Detector,
    clip: &str,
    keyframes: &[Keyframe],
) -> Result<Vec<SampleRecord>, ScanError> {
    let placeholder = SampleRecord {
        clip: clip.to_string(),
        t: -1.0,
        still: -1.0,
        lights: Vec::new(),
    };
    let mut records = Vec::new();
    let mut previous: Option<Mat> = None;

    for keyframe in keyframes {
        let gray = scene_gray(&keyframe.image)?;
        let still = still_fraction(previous.as_ref(), &gray)?;
        records.push(SampleRecord {
            clip: clip.to_string(),
            t: (keyframe.seconds * 100.0).round() / 100.0,
            still: (still * 1000.0).round() / 1000.0,
            lights: detector.traffic_lights(&keyframe.image)?,
        });
        previous = Some(gray);
    }

    if records.is_empty() {
        records.push(placeholder);
    }

    Ok(records)
}

fn main() -> Result<(), ScanError> {
    let arguments: Vec<String> = std::env::args().collect();

    let [_, video_dir, output_path, rest @ ..] = arguments.as_slice() else {
        return Err(ScanError::Usage(USAGE));
    };

    let step = rest
        .first()
        .map_or(Ok(3.0), |text| text.parse())
        .map_err(|_| ScanError::Usage(USAGE))?;
    let output_path = Path::new(output_path);

    let done = already_scanned(output_path)?;
    let paths = clips_to_scan(Path::new(video_dir), &done)?;
    let total = paths.len();
    println!("{total} clips to scan, {} already done", done.len());

    ffmpeg::init()?;

    // The dashcam marks its video as full-range yuvj420p, and FFmpeg warns about that on
    // every frame.
    ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Error);
    let mut detector = Detector::load(Path::new(WEIGHTS))?;
    let mut output = OpenOptions::new()
        .create(true)
        .append(true)
        .open(output_path)?;

    for (count, (path, keyframes)) in start_reader(paths, step)
        .into_iter()
        .enumerate()
    {
        let clip = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();

        // A clip that cannot be read is reported and left out, so the next run tries again.
        let keyframes = match keyframes {
            Ok(keyframes) => keyframes,
            Err(error) => {
                eprintln!("{clip}: {error}");
                continue;
            }
        };

        for record in clip_records(&mut detector, &clip, &keyframes)? {
            writeln!(output, "{}", serde_json::to_string(&record)?)?;
        }

        output.flush()?;
        println!("{}/{total} {clip} samples={}", count + 1, keyframes.len());
    }

    Ok(())
}
