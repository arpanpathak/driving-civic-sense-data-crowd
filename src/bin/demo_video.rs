//! Render the demo video of the 10 March 2024 event: the dashcam video with what a "civic
//! sense" assistant sees and decides drawn over it.
//!
//! Every value on screen is measured from the frames: YOLO11n finds the traffic lights,
//! vehicles and people in every frame, the lamp colour comes from the lit pixels, and
//! optical flow tells whether the car stands still. The rule is the one a careful driver
//! follows: on green, only enter the intersection when there is room on the far side.
//!
//! Each box is followed from frame to frame and eased towards the new detection, so boxes
//! glide instead of jumping. The dashcam's own date stamp is covered and redrawn with
//! today's date.
//!
//! The signal zone, the exit-lane zone and the keep-clear area are fixed pixel regions, set
//! where the car stopped in this clip.
//!
//! The `ffmpeg` program decodes the two clips and encodes the result; frames pass through
//! pipes as raw 1920x1080 BGR.
//!
//! Usage: demo_video FIRST_CLIP SECOND_CLIP OUT.mp4

use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

use chrono::{Local, NaiveDateTime, NaiveTime, TimeDelta};
use opencv::core::{self, CV_8UC3, Mat, Point, Ptr, Rect, Scalar, Vector};
use opencv::freetype::{self, FreeType2};
use opencv::imgproc::{self, FILLED, LINE_AA};
use opencv::prelude::*;
use traffic_light_scan::error::ScanError;
use traffic_light_scan::lights::{Detector, RoadUserKind, Scene};
use traffic_light_scan::motion::{scene_gray, still_fraction};
use traffic_light_scan::record::{Colour, LightRecord};

const USAGE: &str = "demo_video FIRST_CLIP SECOND_CLIP OUT.mp4";

const WEIGHTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/weights/yolo11n_1088x1920.onnx"
);

const FONT_REGULAR: &str = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
const FONT_BOLD: &str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf";

const WIDTH: i32 = 1920;
const HEIGHT: i32 = 1080;
const FRAMES_PER_SECOND: f64 = 30.0;

/// First frame of the first clip to show, while the car still follows the silver sedan
/// towards the intersection.
const FIRST_FRAME: u32 = 450;

/// Frames to show: through the red light and the pedestrian crossing.
const FRAME_COUNT: u32 = 1860;

/// Time of day at FIRST_FRAME on the dashcam clock, 15:13:24, in seconds after midnight.
const CLOCK_START_SECONDS: i64 = 15 * 3600 + 13 * 60 + 24;

/// The dashcam's own date stamp: left, top, right, bottom. It is covered and redrawn.
const DATE_STAMP: [i32; 4] = [0, 1010, 320, 1066];

/// Check whether the car moved every half second.
const MOTION_EVERY: u32 = 15;

/// Share of corners that must stay put for the car to count as standing still.
const STILL_ENOUGH: f64 = 0.5;

/// Where the signal heads for the car's lanes hang, from the approach to the stop line:
/// left, top, right, bottom. Lights elsewhere belong to the cross street or a side road.
const SIGNAL_ZONE: [i32; 4] = [680, 300, 1040, 480];

/// The signal changes only after this many frames in a row agree, so one misread frame
/// does not flip the banner.
const SIGNAL_CONFIRMATIONS: u32 = 6;

/// Where vehicles queue on the far side of the intersection: left, top, right, bottom.
const EXIT_ZONE: [i32; 4] = [600, 560, 1160, 700];

/// This many vehicles in the exit zone mean there is no room to leave the intersection.
const EXIT_FULL: usize = 2;

/// The intersection itself, between the stop line and the far side.
const KEEP_CLEAR: [[i32; 2]; 4] = [[470, 700], [1330, 700], [1760, 780], [80, 780]];

/// Share of a new detection mixed into a followed box each frame.
const BOX_SMOOTHING: f32 = 0.35;

/// A detection continues a followed box when they overlap at least this much.
const MATCH_IOU: f32 = 0.15;

/// A box is shown once it has been seen in this many frames, which hides one-frame misfires.
const SHOW_AFTER_HITS: u32 = 3;

/// A box is dropped after this many frames without a detection.
const DROP_AFTER_MISSES: u32 = 6;

/// Boxes shorter than this get corners but no label tag, so far-away cars stay readable.
const LABEL_MIN_HEIGHT: i32 = 60;

/// People and vehicles the network is less sure of are not shown or counted.
const MIN_ROAD_USER_CONFIDENCE: f32 = 0.4;

const WHITE: [f64; 3] = [255.0, 255.0, 255.0];
const GREY: [f64; 3] = [185.0, 185.0, 185.0];
const BLACK: [f64; 3] = [0.0, 0.0, 0.0];
const GREEN: [f64; 3] = [90.0, 210.0, 40.0];
const AMBER: [f64; 3] = [0.0, 185.0, 255.0];
const RED: [f64; 3] = [60.0, 50.0, 230.0];
const BLUE: [f64; 3] = [255.0, 190.0, 60.0];
const MAGENTA: [f64; 3] = [200.0, 90.0, 255.0];

/// Close to the yellow of the dashcam's own stamp.
const STAMP_YELLOW: [f64; 3] = [40.0, 225.0, 245.0];

/// What the assistant tells the driver.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Decision {
    /// The car is moving; the assistant only watches.
    Watching,

    /// Green, but the exit is full: stay behind the stop line.
    Wait,

    /// Green and room on the far side.
    Go,

    /// Yellow while waiting.
    Changing,

    /// Red while waiting: the intersection stayed clear.
    KeptClear,
}

impl Decision {
    /// Headline, explanation and colour of the banner, if the decision has one.
    fn banner(self) -> Option<(&'static str, &'static str, [f64; 3])> {
        match self {
            Decision::Watching => None,
            Decision::Wait => Some((
                "STOP! WAIT HERE",
                "Green light, but the exit lane is full: don't block the intersection",
                RED,
            )),
            Decision::Go => Some((
                "EXIT CLEAR: GO",
                "There is room on the far side to clear the intersection",
                GREEN,
            )),
            Decision::Changing => Some((
                "LIGHT CHANGING",
                "Good call: entering now would leave you stuck in the intersection",
                AMBER,
            )),
            Decision::KeptClear => Some((
                "INTERSECTION KEPT CLEAR",
                "The light turned red while the far side was still full",
                GREEN,
            )),
        }
    }

    /// Colour and word for the panel.
    fn panel_look(self) -> ([f64; 3], &'static str) {
        match self {
            Decision::Watching => (GREY, "WATCHING"),
            Decision::Wait => (RED, "WAIT"),
            Decision::Go => (GREEN, "GO"),
            Decision::Changing => (AMBER, "WAIT"),
            Decision::KeptClear => (GREEN, "WAIT  (correct)"),
        }
    }
}

/// What a followed box holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Person,
    Vehicle,
    Light,
}

/// One detection in one frame.
struct Sighting {
    kind: Kind,
    bounds: [i32; 4],
}

/// A box followed from frame to frame.
struct Track {
    kind: Kind,

    /// Left, top, right, bottom, eased towards each new detection.
    bounds: [f32; 4],

    /// Frames in which a detection continued this box.
    hits: u32,

    /// Frames in a row without a detection; 0 once matched in the current frame.
    missed: u32,
}

impl Track {
    fn start(sighting: &Sighting) -> Self {
        Self {
            kind: sighting.kind,
            bounds: sighting
                .bounds
                .map(|value| value as f32),
            hits: 1,
            missed: 0,
        }
    }

    /// Ease the box towards a new detection.
    fn continue_with(&mut self, sighting: &Sighting) {
        let seen = sighting
            .bounds
            .map(|value| value as f32);
        self.bounds = std::array::from_fn(|side| {
            self.bounds[side] + BOX_SMOOTHING * (seen[side] - self.bounds[side])
        });
        self.hits += 1;
        self.missed = 0;
    }

    fn visible(&self) -> bool {
        self.hits >= SHOW_AFTER_HITS
    }

    fn pixel_bounds(&self) -> [i32; 4] {
        self.bounds
            .map(|value| value.round() as i32)
    }
}

/// Intersection over union of two boxes.
fn overlap(first: [f32; 4], second: [f32; 4]) -> f32 {
    let width = (first[2].min(second[2]) - first[0].max(second[0])).max(0.0);
    let height = (first[3].min(second[3]) - first[1].max(second[1])).max(0.0);
    let shared = width * height;
    let area = |bounds: [f32; 4]| (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);

    shared / (area(first) + area(second) - shared)
}

/// Continue each followed box with the detection that overlaps it most, start new boxes
/// for the rest, and drop boxes not seen for a while.
fn follow(tracks: &mut Vec<Track>, sightings: &[Sighting]) {
    for track in tracks.iter_mut() {
        track.missed += 1;
    }

    for sighting in sightings {
        let seen = sighting
            .bounds
            .map(|value| value as f32);
        let best = tracks
            .iter_mut()
            .filter(|track| track.kind == sighting.kind && track.missed > 0)
            .map(|track| (overlap(track.bounds, seen), track))
            .filter(|(shared, _)| *shared >= MATCH_IOU)
            .max_by(|first, second| first.0.total_cmp(&second.0));

        match best {
            Some((_, track)) => track.continue_with(sighting),
            None => tracks.push(Track::start(sighting)),
        }
    }

    tracks.retain(|track| track.missed <= DROP_AFTER_MISSES);
}

/// The lights over the car's lanes and every person and vehicle, as sightings.
///
/// The network sometimes boxes one signal head twice (the lamps, and the lamps with their
/// backplate). The lights come most confident first, so a light whose centre falls inside
/// a light already kept is the same head and is skipped.
fn sightings(scene: &Scene) -> Vec<Sighting> {
    let mut sightings: Vec<Sighting> = Vec::new();
    let lights = scene
        .lights
        .iter()
        .filter(|light| in_zone(SIGNAL_ZONE, centre(light.bounds)));

    for light in lights {
        let same_head = sightings
            .iter()
            .any(|kept| in_zone(kept.bounds, centre(light.bounds)));

        if !same_head {
            sightings.push(Sighting {
                kind: Kind::Light,
                bounds: light.bounds,
            });
        }
    }

    let road_users = scene
        .road_users
        .iter()
        .filter(|road_user| road_user.confidence >= MIN_ROAD_USER_CONFIDENCE)
        .map(|road_user| Sighting {
            kind: match road_user.kind {
                RoadUserKind::Person => Kind::Person,
                RoadUserKind::Vehicle => Kind::Vehicle,
            },
            bounds: road_user.bounds,
        });
    sightings.extend(road_users);

    sightings
}

/// Centre of a box.
fn centre([left, top, right, bottom]: [i32; 4]) -> [i32; 2] {
    [(left + right) / 2, (top + bottom) / 2]
}

/// Whether a point lies in a zone given as left, top, right, bottom.
fn in_zone([left, top, right, bottom]: [i32; 4], [x, y]: [i32; 2]) -> bool {
    (left..right).contains(&x) && (top..bottom).contains(&y)
}

/// A vehicle whose wheels (the bottom middle of its box) are in the exit zone.
fn queued(track: &Track) -> bool {
    let [left, _, right, bottom] = track.pixel_bounds();

    track.kind == Kind::Vehicle && in_zone(EXIT_ZONE, [(left + right) / 2, bottom])
}

/// What the assistant knows at the current frame.
#[derive(Default)]
struct Assistant {
    /// Colour of the signal for the car's lanes.
    signal: Colour,

    /// The colour seen in the last frames, which may become the signal.
    candidate: Colour,

    /// How many frames in a row have seen the candidate colour.
    candidate_seen: u32,

    /// When the signal was first seen green, in seconds of the demo.
    green_since: Option<f64>,

    /// When the car came to a stop, or None while it moves.
    stopped_since: Option<f64>,

    /// Boxes followed from frame to frame.
    tracks: Vec<Track>,

    /// Small grey copy of the frame at the last motion check.
    previous_gray: Option<Mat>,
}

impl Assistant {
    /// Take in one network pass.
    ///
    /// The signal is the brightest lit light over the car's lanes; the backs of signal
    /// heads show no lit lamp.
    fn see(&mut self, seconds: f64, scene: &Scene) {
        let brightest = scene
            .lights
            .iter()
            .filter(|light| in_zone(SIGNAL_ZONE, centre(light.bounds)))
            .filter(|light| light.colour != Colour::Unlit)
            .max_by_key(|light| light.green_px + light.warm_px);

        if let Some(light) = brightest {
            self.confirm(light);
        }

        if self.signal == Colour::Green && self.green_since.is_none() {
            self.green_since = Some(seconds);
        }

        follow(&mut self.tracks, &sightings(scene));
    }

    /// Count how often in a row a colour is seen, and make it the signal once confirmed.
    fn confirm(&mut self, light: &LightRecord) {
        self.candidate_seen = if light.colour == self.candidate {
            self.candidate_seen + 1
        } else {
            1
        };
        self.candidate = light.colour;

        if self.candidate_seen >= SIGNAL_CONFIRMATIONS {
            self.signal = light.colour;
        }
    }

    /// Track corners since the last check to tell whether the car stands still.
    fn feel_motion(&mut self, seconds: f64, frame: &Mat) -> Result<(), ScanError> {
        let gray = scene_gray(frame)?;
        let still = still_fraction(self.previous_gray.as_ref(), &gray)? >= STILL_ENOUGH;
        self.previous_gray = Some(gray);

        self.stopped_since = if still {
            self.stopped_since.or(Some(seconds))
        } else {
            None
        };

        Ok(())
    }

    /// Shown vehicles waiting in the exit zone.
    fn queued(&self) -> usize {
        self.tracks
            .iter()
            .filter(|track| track.visible() && queued(track))
            .count()
    }

    /// The rule: wait on green while the exit is full.
    fn decision(&self) -> Decision {
        let stopped = self.stopped_since.is_some();
        let exit_full = self.queued() >= EXIT_FULL;

        match (stopped, self.signal, exit_full) {
            (false, _, _) | (true, Colour::Unlit, _) => Decision::Watching,
            (true, Colour::Green, true) => Decision::Wait,
            (true, Colour::Green, false) => Decision::Go,
            (true, Colour::Yellow, _) => Decision::Changing,
            (true, Colour::Red, _) => Decision::KeptClear,
        }
    }
}

fn colour([blue, green, red]: [f64; 3]) -> Scalar {
    Scalar::new(blue, green, red, 0.0)
}

fn rect([left, top, right, bottom]: [i32; 4]) -> Rect {
    Rect::new(left, top, right - left, bottom - top)
}

/// Which font to write with.
#[derive(Clone, Copy)]
enum Weight {
    Regular,
    Bold,
}

/// Writes anti-aliased text with TrueType fonts.
struct Painter {
    regular: Ptr<FreeType2>,
    bold: Ptr<FreeType2>,
}

impl Painter {
    fn load() -> Result<Self, ScanError> {
        let mut regular = freetype::create_free_type2()?;
        regular.load_font_data(FONT_REGULAR, 0)?;

        let mut bold = freetype::create_free_type2()?;
        bold.load_font_data(FONT_BOLD, 0)?;

        Ok(Self { regular, bold })
    }

    fn font(&mut self, weight: Weight) -> &mut Ptr<FreeType2> {
        match weight {
            Weight::Regular => &mut self.regular,
            Weight::Bold => &mut self.bold,
        }
    }

    /// Write text `height` pixels tall with its baseline starting at `origin`.
    ///
    /// FreeType places text by the top of its em box, which sits `height` above the baseline.
    fn text(
        &mut self,
        frame: &mut Mat,
        words: &str,
        origin: Point,
        height: i32,
        weight: Weight,
        paint: [f64; 3],
    ) -> Result<(), ScanError> {
        self.font(weight).put_text(
            frame,
            words,
            Point::new(origin.x, origin.y - height),
            height,
            colour(paint),
            FILLED,
            LINE_AA,
            false,
        )?;

        Ok(())
    }

    /// Width of a piece of text in pixels.
    fn width(&mut self, words: &str, height: i32, weight: Weight) -> Result<i32, ScanError> {
        let mut baseline = 0;
        let size = self
            .font(weight)
            .get_text_size(words, height, FILLED, &mut baseline)?;

        Ok(size.width)
    }

    /// Write text centred across the frame.
    fn centred(
        &mut self,
        frame: &mut Mat,
        words: &str,
        baseline: i32,
        height: i32,
        weight: Weight,
    ) -> Result<(), ScanError> {
        let left = (WIDTH - self.width(words, height, weight)?) / 2;

        self.text(
            frame,
            words,
            Point::new(left, baseline),
            height,
            weight,
            WHITE,
        )
    }
}

/// Mix `tint` into `frame`: `opacity` of the tint, the rest of the frame.
fn blend(frame: &mut Mat, tint: &Mat, opacity: f64) -> Result<(), ScanError> {
    let background = frame.try_clone()?;
    core::add_weighted(&background, 1.0 - opacity, tint, opacity, 0.0, frame, -1)?;

    Ok(())
}

/// Paint a see-through rectangle.
fn shade(frame: &mut Mat, area: Rect, paint: [f64; 3], opacity: f64) -> Result<(), ScanError> {
    let mut region = frame.roi_mut(area)?;
    let background = region.try_clone()?;
    let solid = Mat::new_rows_cols_with_default(area.height, area.width, CV_8UC3, colour(paint))?;

    core::add_weighted(
        &background,
        1.0 - opacity,
        &solid,
        opacity,
        0.0,
        &mut region,
        -1,
    )?;

    Ok(())
}

/// Cover the dashcam's date stamp with the colour of the hood next to it and write today's
/// date with the time of day running on.
fn draw_date(
    frame: &mut Mat,
    painter: &mut Painter,
    clock: NaiveDateTime,
) -> Result<(), ScanError> {
    let [left, top, right, bottom] = DATE_STAMP;
    let hood = Rect::new(right + 10, top, 300, bottom - top);
    let hood_colour = core::mean(&frame.roi(hood)?, &core::no_array())?;
    imgproc::rectangle(frame, rect(DATE_STAMP), hood_colour, FILLED, LINE_AA, 0)?;

    let stamp = clock
        .format("%Y/%m/%d  %H:%M:%S")
        .to_string();
    let origin = Point::new(left + 22, bottom - 18);

    painter.text(frame, &stamp, origin, 26, Weight::Bold, STAMP_YELLOW)
}

/// Paint the intersection red and write KEEP CLEAR on it.
fn draw_keep_clear(frame: &mut Mat, painter: &mut Painter) -> Result<(), ScanError> {
    let corners = KEEP_CLEAR
        .iter()
        .map(|&[x, y]| Point::new(x, y));
    let polygon = Vector::<Vector<Point>>::from_iter([Vector::from_iter(corners)]);
    let mut tint = frame.try_clone()?;
    imgproc::fill_poly_def(&mut tint, &polygon, colour(RED))?;

    blend(frame, &tint, 0.32)?;
    imgproc::polylines(frame, &polygon, true, colour(RED), 2, LINE_AA, 0)?;

    painter.centred(frame, "KEEP CLEAR", 758, 44, Weight::Bold)
}

/// A detection box in the style of a driving-assist display: a faint fill (painted
/// earlier), a thin outline, solid corners, and a label tag above it.
fn draw_box(
    frame: &mut Mat,
    painter: &mut Painter,
    bounds: [i32; 4],
    paint: [f64; 3],
    label: Option<&str>,
) -> Result<(), ScanError> {
    let [left, top, right, bottom] = bounds;
    imgproc::rectangle(frame, rect(bounds), colour(paint), 1, LINE_AA, 0)?;

    let corner = ((right - left).min(bottom - top) / 4).clamp(4, 22);
    let corners = [
        [(left, top + corner), (left, top), (left + corner, top)],
        [(right - corner, top), (right, top), (right, top + corner)],
        [
            (right, bottom - corner),
            (right, bottom),
            (right - corner, bottom),
        ],
        [
            (left + corner, bottom),
            (left, bottom),
            (left, bottom - corner),
        ],
    ]
    .map(|points| Vector::from_iter(points.map(|(x, y)| Point::new(x, y))));
    let corners = Vector::<Vector<Point>>::from_iter(corners);
    imgproc::polylines(frame, &corners, false, colour(paint), 3, LINE_AA, 0)?;

    let Some(label) = label else {
        return Ok(());
    };

    let tag_top = if top >= 24 { top - 22 } else { top };

    draw_tag(frame, painter, label, Point::new(left - 1, tag_top), paint)
}

/// A solid label tag 22 pixels tall with its top left corner at `corner`.
fn draw_tag(
    frame: &mut Mat,
    painter: &mut Painter,
    label: &str,
    corner: Point,
    paint: [f64; 3],
) -> Result<(), ScanError> {
    let tag_width = painter.width(label, 15, Weight::Bold)? + 12;
    let tag = Rect::new(corner.x, corner.y, tag_width, 22);
    imgproc::rectangle(frame, tag, colour(paint), FILLED, LINE_AA, 0)?;

    let baseline = Point::new(corner.x + 6, corner.y + 17);
    painter.text(frame, label, baseline, 15, Weight::Bold, BLACK)
}

/// Colour and name of a signal colour.
fn signal_look(signal: Colour) -> ([f64; 3], &'static str) {
    match signal {
        Colour::Green => (GREEN, "GREEN"),
        Colour::Yellow => (AMBER, "YELLOW"),
        Colour::Red => (RED, "RED"),
        Colour::Unlit => (GREY, "--"),
    }
}

/// Colour and label of a followed box. Lights take the confirmed signal colour.
fn track_look(track: &Track, assistant: &Assistant) -> ([f64; 3], String) {
    let stopped = assistant.stopped_since.is_some();

    match (track.kind, stopped && queued(track)) {
        (Kind::Light, _) => {
            let (paint, name) = signal_look(assistant.signal);
            (paint, name.to_string())
        }
        (Kind::Person, _) => (MAGENTA, "pedestrian".to_string()),
        (Kind::Vehicle, true) => (AMBER, "queued".to_string()),
        (Kind::Vehicle, false) => (BLUE, "vehicle".to_string()),
    }
}

/// Boxes around the lights, vehicles and people, and the exit zone once the car has stopped.
fn draw_detections(
    frame: &mut Mat,
    painter: &mut Painter,
    assistant: &Assistant,
) -> Result<(), ScanError> {
    // The exit zone gets an outline and a tag in its bottom left corner, clear of the cars.
    if assistant.stopped_since.is_some() {
        let [left, _, _, bottom] = EXIT_ZONE;
        draw_box(frame, painter, EXIT_ZONE, AMBER, None)?;
        draw_tag(
            frame,
            painter,
            "EXIT LANE",
            Point::new(left, bottom - 22),
            AMBER,
        )?;
    }

    let mut boxes: Vec<([i32; 4], [f64; 3], Option<String>)> = Vec::new();

    for track in assistant
        .tracks
        .iter()
        .filter(|track| track.visible())
    {
        let (paint, label) = track_look(track, assistant);
        let bounds = track.pixel_bounds();
        let tall_enough = bounds[3] - bounds[1] >= LABEL_MIN_HEIGHT || track.kind == Kind::Light;
        boxes.push((bounds, paint, tall_enough.then_some(label)));
    }

    let mut tint = frame.try_clone()?;

    for (bounds, paint, _) in &boxes {
        imgproc::rectangle(&mut tint, rect(*bounds), colour(*paint), FILLED, LINE_AA, 0)?;
    }

    blend(frame, &tint, 0.16)?;

    for (bounds, paint, label) in &boxes {
        draw_box(frame, painter, *bounds, *paint, label.as_deref())?;
    }

    Ok(())
}

/// The panel in the top left corner: signal, car, exit lane and decision.
fn draw_panel(
    frame: &mut Mat,
    painter: &mut Painter,
    assistant: &Assistant,
    seconds: f64,
) -> Result<(), ScanError> {
    let (decision_paint, decision_name) = assistant.decision().panel_look();
    shade(frame, Rect::new(30, 30, 600, 236), BLACK, 0.62)?;
    shade(frame, Rect::new(30, 30, 6, 236), decision_paint, 1.0)?;

    let title = Point::new(56, 74);
    painter.text(frame, "CIVIC SENSE ASSIST", title, 26, Weight::Bold, WHITE)?;

    let (signal_paint, signal_name) = signal_look(assistant.signal);
    let signal_state = match (assistant.signal, assistant.green_since) {
        (Colour::Green, Some(since)) => format!("{signal_name}  for {:.0} s", seconds - since),
        _ => signal_name.to_string(),
    };

    let (car_paint, car_state) = match assistant.stopped_since {
        Some(since) => (WHITE, format!("STOPPED  {:.0} s", seconds - since)),
        None => (BLUE, "MOVING".to_string()),
    };

    let queued = assistant.queued();
    let (exit_paint, exit_state) = match (assistant.stopped_since, queued >= EXIT_FULL) {
        (None, _) => (GREY, "--".to_string()),
        (Some(_), true) => (RED, format!("FULL  {queued} vehicles queued")),
        (Some(_), false) => (GREEN, format!("ROOM  {queued} vehicles")),
    };

    let rows = [
        ("Signal", signal_paint, signal_state),
        ("Car", car_paint, car_state),
        ("Exit lane", exit_paint, exit_state),
        ("Decision", decision_paint, decision_name.to_string()),
    ];

    for (row, (label, paint, value)) in (0..).zip(rows) {
        let baseline = 122 + 42 * row;
        painter.text(
            frame,
            label,
            Point::new(56, baseline),
            22,
            Weight::Regular,
            GREY,
        )?;
        painter.text(
            frame,
            &value,
            Point::new(220, baseline),
            22,
            Weight::Bold,
            paint,
        )?;
    }

    Ok(())
}

/// The decision banner over the car's hood.
fn draw_banner(
    frame: &mut Mat,
    painter: &mut Painter,
    decision: Decision,
) -> Result<(), ScanError> {
    let Some((headline, explanation, paint)) = decision.banner() else {
        return Ok(());
    };

    shade(frame, Rect::new(360, 880, 1200, 146), paint, 0.88)?;
    painter.centred(frame, headline, 958, 58, Weight::Bold)?;

    painter.centred(frame, explanation, 1004, 25, Weight::Regular)
}

/// Everything drawn over one frame.
fn draw(
    frame: &mut Mat,
    painter: &mut Painter,
    assistant: &Assistant,
    clock: NaiveDateTime,
    seconds: f64,
) -> Result<(), ScanError> {
    let decision = assistant.decision();
    draw_date(frame, painter, clock)?;

    if decision == Decision::Wait {
        draw_keep_clear(frame, painter)?;
    }

    draw_detections(frame, painter, assistant)?;
    draw_panel(frame, painter, assistant, seconds)?;

    draw_banner(frame, painter, decision)
}

/// The ffmpeg program that decodes the two clips one after the other into raw frames.
fn start_decoder(first_clip: &str, second_clip: &str) -> Result<Child, ScanError> {
    let filter = format!(
        "[0:v][1:v]concat=n=2:v=1,select=gte(n\\,{FIRST_FRAME}),\
         scale={WIDTH}:{HEIGHT}:flags=lanczos"
    );
    let frame_count = FRAME_COUNT.to_string();

    let decoder = Command::new("ffmpeg")
        .args(["-v", "error", "-i", first_clip, "-i", second_clip])
        .args(["-filter_complex", &filter, "-vsync", "0"])
        .args(["-frames:v", &frame_count, "-f", "rawvideo"])
        .args(["-pix_fmt", "bgr24", "-"])
        .stdout(Stdio::piped())
        .spawn()?;

    Ok(decoder)
}

/// The ffmpeg program that encodes raw frames into an H.264 MP4 for LinkedIn.
fn start_encoder(output: &str) -> Result<Child, ScanError> {
    let size = format!("{WIDTH}x{HEIGHT}");
    let rate = FRAMES_PER_SECOND.to_string();

    let encoder = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"])
        .args(["-s", &size, "-r", &rate, "-i", "-"])
        .args(["-c:v", "libx264", "-preset", "slow", "-crf", "17"])
        .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart", output])
        .stdin(Stdio::piped())
        .spawn()?;

    Ok(encoder)
}

/// Fill `frame` with the next decoded frame; false once the decoder has no more.
fn read_frame(decoded: &mut ChildStdout, frame: &mut Mat) -> Result<bool, ScanError> {
    match decoded.read_exact(frame.data_bytes_mut()?) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn main() -> Result<(), ScanError> {
    let arguments: Vec<String> = std::env::args().collect();

    let [_, first_clip, second_clip, output] = arguments.as_slice() else {
        return Err(ScanError::Usage(USAGE));
    };

    let mut decoder = start_decoder(first_clip, second_clip)?;
    let mut encoder = start_encoder(output)?;
    let mut decoded = decoder
        .stdout
        .take()
        .ok_or(ScanError::NoPipe("decoder output"))?;
    let mut encoded = encoder
        .stdin
        .take()
        .ok_or(ScanError::NoPipe("encoder input"))?;

    let mut detector = Detector::load(Path::new(WEIGHTS))?;
    let mut painter = Painter::load()?;
    let mut frame = Mat::new_rows_cols_with_default(HEIGHT, WIDTH, CV_8UC3, Scalar::all(0.0))?;
    let mut assistant = Assistant::default();
    let clock_start = Local::now()
        .date_naive()
        .and_time(NaiveTime::MIN)
        + TimeDelta::seconds(CLOCK_START_SECONDS);
    let mut frame_index: u32 = 0;

    while read_frame(&mut decoded, &mut frame)? {
        let seconds = f64::from(frame_index) / FRAMES_PER_SECOND;
        let clock = clock_start + TimeDelta::milliseconds((seconds * 1000.0) as i64);
        assistant.see(seconds, &detector.scene(&frame)?);

        if frame_index.is_multiple_of(MOTION_EVERY) {
            assistant.feel_motion(seconds, &frame)?;
            eprintln!(
                "{seconds:5.1} s  signal {:?}  stopped {}  queued {}",
                assistant.signal,
                assistant.stopped_since.is_some(),
                assistant.queued()
            );
        }

        draw(&mut frame, &mut painter, &assistant, clock, seconds)?;
        encoded.write_all(frame.data_bytes()?)?;
        frame_index += 1;
    }

    // Closing the pipe tells the encoder the video has ended.
    drop(encoded);

    for mut program in [decoder, encoder] {
        let status = program.wait()?;

        if !status.success() {
            return Err(ScanError::FfmpegProgram(status));
        }
    }

    println!("{output}: {frame_index} frames");

    Ok(())
}
