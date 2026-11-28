//! Finding moments where the car waited on a green light and the light then turned red.
//!
//! The samples of consecutive one-minute clips are joined into one timeline per drive. A
//! stop is a run of samples where the car stands still. While the car stands still, a
//! signal head stays at the same place in the frame, so each head's colours can be followed
//! through the stop. An event is a head that shows green and later red, inside one stop.

use std::cmp::Reverse;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use chrono::{NaiveDateTime, TimeDelta};
use serde::Serialize;

use crate::error::ScanError;
use crate::record::{Colour, LightRecord, SampleRecord};

/// A sample with at least this share of still corners counts as standing still.
const STILL_ENOUGH: f64 = 0.5;

/// Lights below this YOLO confidence are ignored.
const MIN_LIGHT_CONFIDENCE: f64 = 0.4;

/// Detections closer than this (in pixels, x plus y) belong to the same signal head.
const SAME_HEAD_PIXELS: f64 = 60.0;

/// Green sightings needed while standing still. One sighting is usually the light about to
/// turn yellow as the car comes to a stop; two (about ten seconds at one sample every five)
/// means the car really sat on a green light.
const MIN_GREEN_SAMPLES: usize = 2;

/// A gap in recording longer than this starts a new drive.
const NEW_DRIVE_GAP_SECONDS: i64 = 30;

/// Format of the times written into events.
const TIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S";

/// One lit traffic light in a sample: its centre and colour.
#[derive(Clone, Copy, Debug)]
struct LitLight {
    x: f64,
    y: f64,
    colour: Colour,
}

/// One scanned keyframe reduced to what the event rule needs.
#[derive(Clone, Debug)]
pub struct Sample {
    clip: String,
    time: NaiveDateTime,
    stopped: bool,
    moving: bool,
    lights: Vec<LitLight>,
}

/// One signal head seen during a stop: where it hangs in the frame and its colours.
struct SignalHead<'a> {
    x: f64,
    y: f64,
    history: Vec<(&'a Sample, Colour)>,
}

/// A head that went green, then red, while the car stood still.
#[derive(Debug, Serialize)]
pub struct Event {
    /// First sample of the stop.
    pub stop_start: String,

    /// Length of the stop in seconds.
    pub stop_seconds: f64,

    /// When the head was first seen green.
    pub green_at: String,

    /// When the same head was next seen red.
    pub red_at: String,

    /// Green sightings between the two.
    pub green_samples: usize,

    /// Every clip the stop touches.
    pub clips: Vec<String>,

    /// Centre of the signal head that changed, in pixels of the 3840x2160 frame.
    pub head: [f64; 2],
}

/// What one signal head did during a stop.
struct Change<'a> {
    green: &'a Sample,
    red: &'a Sample,
    green_samples: usize,
    head: [f64; 2],
}

/// The dashcam names clips by their start time: YYYYMMDDHHMMSS, then two more digits.
pub fn clip_start_time(clip: &str) -> Result<NaiveDateTime, ScanError> {
    let stamp = clip
        .get(..14)
        .ok_or_else(|| ScanError::ClipName(clip.to_string()))?;

    NaiveDateTime::parse_from_str(stamp, "%Y%m%d%H%M%S")
        .map_err(|_parse_error| ScanError::ClipName(clip.to_string()))
}

/// Centre and colour of a confident, lit traffic light.
fn lit_light(light: &LightRecord) -> Option<LitLight> {
    let lit = matches!(light.colour, Colour::Red | Colour::Yellow | Colour::Green);

    if light.confidence < MIN_LIGHT_CONFIDENCE || !lit {
        return None;
    }

    let [left, top, right, bottom] = light.bounds.map(f64::from);

    Some(LitLight {
        x: (left + right) / 2.0,
        y: (top + bottom) / 2.0,
        colour: light.colour,
    })
}

/// One scan record as a sample, or None for the placeholder of an unreadable clip.
fn sample(record: SampleRecord) -> Result<Option<Sample>, ScanError> {
    if record.t < 0.0 {
        return Ok(None);
    }

    let time = clip_start_time(&record.clip)? + TimeDelta::milliseconds((record.t * 1000.0) as i64);

    Ok(Some(Sample {
        time,
        stopped: record.still >= STILL_ENOUGH,
        moving: (0.0..STILL_ENOUGH).contains(&record.still),
        lights: record
            .lights
            .iter()
            .filter_map(lit_light)
            .collect(),
        clip: record.clip,
    }))
}

/// Every sample from every scan file, in time order.
pub fn load_samples(paths: &[impl AsRef<Path>]) -> Result<Vec<Sample>, ScanError> {
    let mut samples = Vec::new();

    for path in paths {
        for line in BufReader::new(File::open(path)?).lines() {
            let record: SampleRecord = serde_json::from_str(&line?)?;
            samples.extend(sample(record)?);
        }
    }

    samples.sort_by_key(|sample| sample.time);

    Ok(samples)
}

/// Split the timeline wherever the recording stops for more than NEW_DRIVE_GAP_SECONDS.
pub fn drives(samples: &[Sample]) -> Vec<&[Sample]> {
    let gap = TimeDelta::seconds(NEW_DRIVE_GAP_SECONDS);

    samples
        .chunk_by(|previous, next| next.time - previous.time <= gap)
        .collect()
}

/// Runs of samples where the car stands still.
///
/// The first sample of every clip has no motion reading; it neither starts nor ends a run.
pub fn stops(drive: &[Sample]) -> Vec<&[Sample]> {
    drive
        .split(|sample| sample.moving)
        .filter(|run| run.iter().any(|sample| sample.stopped))
        .collect()
}

/// Colour history of each signal head seen during one stop.
///
/// A detection within SAME_HEAD_PIXELS of a head's first sighting belongs to that head.
fn signal_heads(stop: &[Sample]) -> Vec<SignalHead<'_>> {
    let sightings = stop.iter().flat_map(|sample| {
        sample
            .lights
            .iter()
            .map(move |light| (sample, light))
    });
    let mut heads: Vec<SignalHead> = Vec::new();

    for (sample, light) in sightings {
        let near = |head: &&mut SignalHead| {
            (head.x - light.x).abs() + (head.y - light.y).abs() < SAME_HEAD_PIXELS
        };

        match heads.iter_mut().find(near) {
            Some(head) => head
                .history
                .push((sample, light.colour)),
            None => heads.push(SignalHead {
                x: light.x,
                y: light.y,
                history: vec![(sample, light.colour)],
            }),
        }
    }

    heads
}

/// When one head was first green, when it next showed red, and how many green sightings.
///
/// Green seen after the red is ignored: that is the light turning green again before the
/// car leaves.
fn green_then_red<'a>(head: &SignalHead<'a>) -> Option<Change<'a>> {
    let first_green = head
        .history
        .iter()
        .position(|(_, colour)| *colour == Colour::Green)?;
    let after_green = &head.history[first_green..];
    let first_red = after_green
        .iter()
        .position(|(_, colour)| *colour == Colour::Red)?;
    let greens = after_green[..first_red]
        .iter()
        .filter(|(_, colour)| *colour == Colour::Green)
        .count();

    Some(Change {
        green: after_green[0].0,
        red: after_green[first_red].0,
        green_samples: greens,
        head: [head.x, head.y],
    })
}

/// The stop's best signal head that went green, then red; the most green sightings wins.
pub fn waited_on_green(stop: &[Sample]) -> Option<Event> {
    let heads = signal_heads(stop);
    // On a tie the head seen first wins, so take the first maximum, not the last.
    let change = heads
        .iter()
        .filter_map(green_then_red)
        .filter(|change| change.green_samples >= MIN_GREEN_SAMPLES)
        .min_by_key(|change| Reverse(change.green_samples))?;
    let (first, last) = (stop.first()?, stop.last()?);
    let mut clips: Vec<String> = stop
        .iter()
        .map(|sample| sample.clip.clone())
        .collect();
    // Recordings can overlap, so samples of two clips interleave; sort before dedup.
    clips.sort();
    clips.dedup();

    Some(Event {
        stop_start: first
            .time
            .format(TIME_FORMAT)
            .to_string(),
        stop_seconds: (last.time - first.time).as_seconds_f64(),
        green_at: change
            .green
            .time
            .format(TIME_FORMAT)
            .to_string(),
        red_at: change
            .red
            .time
            .format(TIME_FORMAT)
            .to_string(),
        green_samples: change.green_samples,
        clips,
        head: change.head,
    })
}
