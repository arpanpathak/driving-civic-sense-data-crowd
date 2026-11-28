//! Finding traffic lights with YOLO11n on the GPU and telling which lamp is lit. The same
//! network pass also finds the vehicles and people, which the demo video draws.
//!
//! The network is YOLO11n trained on COCO, exported to ONNX for a 1920x1088 input, and run
//! through OpenCV's DNN module with its CUDA backend in half precision. Pre- and
//! post-processing follow Ultralytics: letterbox with grey padding, a box keeps only its
//! best class, then non-maximum suppression within each class.

use std::path::Path;

use opencv::core::{self, BORDER_CONSTANT, CV_32F, Mat, Rect, Scalar, Size};
use opencv::dnn::{self, Net};
use opencv::imgproc::{self, COLOR_BGR2HSV, INTER_LINEAR};
use opencv::prelude::*;

use crate::error::ScanError;
use crate::record::{Colour, LightRecord};

/// Network input width.
const INPUT_WIDTH: i32 = 1920;

/// Network input height (1080 rounded up to a multiple of 32).
const INPUT_HEIGHT: i32 = 1088;

/// COCO class id of "traffic light".
const COCO_TRAFFIC_LIGHT: usize = 9;

/// COCO class ids of person, bicycle, car, motorcycle, bus and truck.
const COCO_ROAD_USERS: [(usize, RoadUserKind); 6] = [
    (0, RoadUserKind::Person),
    (1, RoadUserKind::Vehicle),
    (2, RoadUserKind::Vehicle),
    (3, RoadUserKind::Vehicle),
    (5, RoadUserKind::Vehicle),
    (7, RoadUserKind::Vehicle),
];

/// Number of COCO classes the network scores.
const COCO_CLASSES: usize = 80;

/// Lowest confidence kept.
const MIN_CONFIDENCE: f32 = 0.25;

/// Boxes overlapping more than this are the same light.
const NMS_IOU: f32 = 0.7;

/// Lights lower than this share of the frame height are below the horizon: brake lights.
const LIGHT_MAX_TOP: f64 = 0.65;

/// A lit lamp whose centre sits above this share of the box height is the red lamp.
const RED_LAMP_BELOW: f64 = 0.42;

/// One detection in original image coordinates.
#[derive(Clone, Copy)]
struct Detection {
    class: usize,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    confidence: f32,
}

/// What kind of road user a box holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoadUserKind {
    Person,
    Vehicle,
}

/// A person or vehicle in the frame.
#[derive(Clone, Copy, Debug)]
pub struct RoadUser {
    /// Person or vehicle.
    pub kind: RoadUserKind,

    /// Left, top, right, bottom in pixels of the frame.
    pub bounds: [i32; 4],

    /// YOLO confidence.
    pub confidence: f32,
}

/// Everything the network found in one frame.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Traffic lights in the upper part of the frame, each with its lit colour.
    pub lights: Vec<LightRecord>,

    /// People and vehicles anywhere in the frame.
    pub road_users: Vec<RoadUser>,
}

impl Detection {
    /// Intersection over union with another box.
    fn iou(&self, other: &Detection) -> f32 {
        let width = (self.right.min(other.right) - self.left.max(other.left)).max(0.0);
        let height = (self.bottom.min(other.bottom) - self.top.max(other.top)).max(0.0);
        let overlap = width * height;

        overlap / (self.area() + other.area() - overlap)
    }

    fn area(&self) -> f32 {
        (self.right - self.left) * (self.bottom - self.top)
    }
}

/// YOLO11n traffic-light detector.
pub struct Detector {
    net: Net,
}

impl Detector {
    /// Load the ONNX network and put it on the GPU.
    pub fn load(onnx: &Path) -> Result<Self, ScanError> {
        let mut net = dnn::read_net_from_onnx(onnx)?;

        // OpenCV 4.10 fails an assertion when it fuses layers of YOLO11's attention block.
        net.enable_fusion(false)?;
        net.set_preferable_backend(dnn::DNN_BACKEND_CUDA)?;
        net.set_preferable_target(dnn::DNN_TARGET_CUDA_FP16)?;

        Ok(Self { net })
    }

    /// Traffic lights in the upper part of the frame, each with its lit colour.
    pub fn traffic_lights(&mut self, image: &Mat) -> Result<Vec<LightRecord>, ScanError> {
        Ok(self.scene(image)?.lights)
    }

    /// Traffic lights, people and vehicles in one pass of the network.
    pub fn scene(&mut self, image: &Mat) -> Result<Scene, ScanError> {
        let (scale, pad_top) = self.run(image)?;
        let output = self.net.forward_single_def()?;
        let detections = best_class_boxes(&output, scale, pad_top)?;
        let mut road_users = Vec::new();

        for (class, kind) in COCO_ROAD_USERS {
            road_users.extend(
                non_maximum_suppression(of_class(&detections, class))
                    .iter()
                    .map(|detection| RoadUser {
                        kind,
                        bounds: clipped_box(detection, image.cols(), image.rows()),
                        confidence: detection.confidence,
                    }),
            );
        }

        Ok(Scene {
            lights: coloured_lights(image, &detections)?,
            road_users,
        })
    }

    /// Letterbox the frame to 1920x1088 and feed it to the network.
    ///
    /// Returns the scale and the grey rows added on top, to map boxes back.
    fn run(&mut self, image: &Mat) -> Result<(f32, i32), ScanError> {
        let scale = (INPUT_WIDTH as f32 / image.cols() as f32)
            .min(INPUT_HEIGHT as f32 / image.rows() as f32);
        let width = (image.cols() as f32 * scale).round() as i32;
        let height = (image.rows() as f32 * scale).round() as i32;
        let pad_top = ((INPUT_HEIGHT - height) as f32 / 2.0 - 0.1).round() as i32;
        let pad_bottom = INPUT_HEIGHT - height - pad_top;
        let pad_left = ((INPUT_WIDTH - width) as f32 / 2.0 - 0.1).round() as i32;
        let pad_right = INPUT_WIDTH - width - pad_left;

        let mut resized = Mat::default();
        imgproc::resize(
            image,
            &mut resized,
            Size::new(width, height),
            0.0,
            0.0,
            INTER_LINEAR,
        )?;

        let mut padded = Mat::default();
        let grey = Scalar::all(114.0);
        core::copy_make_border(
            &resized,
            &mut padded,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            BORDER_CONSTANT,
            grey,
        )?;

        let input_size = Size::new(INPUT_WIDTH, INPUT_HEIGHT);
        let blob = dnn::blob_from_image(
            &padded,
            1.0 / 255.0,
            input_size,
            Scalar::all(0.0),
            true,
            false,
            CV_32F,
        )?;
        self.net.set_input_def(&blob)?;

        Ok((scale, pad_top))
    }
}

/// Traffic lights above the horizon, each with its lit colour.
fn coloured_lights(image: &Mat, detections: &[Detection]) -> Result<Vec<LightRecord>, ScanError> {
    let traffic_lights = non_maximum_suppression(of_class(detections, COCO_TRAFFIC_LIGHT));
    let horizon = LIGHT_MAX_TOP * f64::from(image.rows());
    let above_horizon = traffic_lights
        .iter()
        .map(|detection| {
            (
                detection,
                clipped_box(detection, image.cols(), image.rows()),
            )
        })
        .filter(|(_, bounds)| f64::from(bounds[1]) <= horizon);
    let mut lights = Vec::new();

    for (detection, bounds) in above_horizon {
        let colour = lit_colour(image, bounds)?;
        let confidence = (f64::from(detection.confidence) * 1000.0).round() / 1000.0;
        lights.push(LightRecord {
            bounds,
            confidence,
            ..colour
        });
    }

    Ok(lights)
}

/// The detections of one COCO class.
fn of_class(detections: &[Detection], class: usize) -> Vec<Detection> {
    detections
        .iter()
        .filter(|detection| detection.class == class)
        .copied()
        .collect()
}

/// Every box with its best class, when that class scores above MIN_CONFIDENCE, mapped back
/// to the original frame.
///
/// The output is 84 rows (4 box values, then 80 class scores) by one column per anchor.
fn best_class_boxes(output: &Mat, scale: f32, pad_top: i32) -> Result<Vec<Detection>, ScanError> {
    let shape = output.mat_size().to_vec();

    let [1, rows, anchors] = shape[..] else {
        return Err(ScanError::YoloOutput(shape));
    };

    if rows as usize != 4 + COCO_CLASSES {
        return Err(ScanError::YoloOutput(shape));
    }

    let anchors = anchors as usize;
    let values = output.data_typed::<f32>()?;
    let value = |row: usize, anchor: usize| values[row * anchors + anchor];
    let mut boxes = Vec::new();

    for anchor in 0..anchors {
        let scores = (0..COCO_CLASSES).map(|class| value(4 + class, anchor));
        let (best_class, best_score) =
            scores.enumerate().fold(
                (0, f32::MIN),
                |best, score| if score.1 > best.1 { score } else { best },
            );

        if best_score <= MIN_CONFIDENCE {
            continue;
        }

        let (centre_x, centre_y) = (value(0, anchor), value(1, anchor) - pad_top as f32);
        let (half_width, half_height) = (value(2, anchor) / 2.0, value(3, anchor) / 2.0);
        boxes.push(Detection {
            class: best_class,
            left: (centre_x - half_width) / scale,
            top: (centre_y - half_height) / scale,
            right: (centre_x + half_width) / scale,
            bottom: (centre_y + half_height) / scale,
            confidence: best_score,
        });
    }

    Ok(boxes)
}

/// Keep the most confident box of each group of overlapping boxes, most confident first.
fn non_maximum_suppression(mut boxes: Vec<Detection>) -> Vec<Detection> {
    boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();

    for candidate in boxes {
        if kept
            .iter()
            .all(|winner| winner.iou(&candidate) <= NMS_IOU)
        {
            kept.push(candidate);
        }
    }

    kept
}

/// The box as whole pixels inside the frame: left, top, right, bottom.
fn clipped_box(detection: &Detection, width: i32, height: i32) -> [i32; 4] {
    let clip = |value: f32, limit: i32| value.clamp(0.0, limit as f32) as i32;

    [
        clip(detection.left, width),
        clip(detection.top, height),
        clip(detection.right, width),
        clip(detection.bottom, height),
    ]
}

/// Which lamp of a traffic light is lit.
///
/// Green is easy to tell by hue. A lit red LED often saturates the camera and looks orange
/// or yellow in the middle, so red and yellow are told apart by where the lit lamp sits in
/// the housing: red at the top, yellow in the middle. `row` runs from 0 (top) to 1 (bottom).
fn lit_colour(image: &Mat, [left, top, right, bottom]: [i32; 4]) -> Result<LightRecord, ScanError> {
    let unlit = LightRecord {
        colour: Colour::Unlit,
        row: -1.0,
        ..LightRecord::default()
    };

    if right <= left || bottom <= top {
        return Ok(unlit);
    }

    let crop = image.roi(Rect::new(left, top, right - left, bottom - top))?;
    let mut hsv = Mat::default();
    imgproc::cvt_color_def(&crop, &mut hsv, COLOR_BGR2HSV)?;

    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let lamps = LampPixels::count(hsv.data_bytes()?, width);
    let (count, row_sum) = lamps.brighter();
    let enough = count as f64 >= (0.02 * (width * height) as f64).max(4.0);
    let row = if count > 0 {
        row_sum as f64 / count as f64 / height as f64
    } else {
        -1.0
    };

    let colour = match (enough, lamps.green_wins(), row < RED_LAMP_BELOW) {
        (false, _, _) => Colour::Unlit,
        (true, true, _) => Colour::Green,
        (true, false, true) => Colour::Red,
        (true, false, false) => Colour::Yellow,
    };

    Ok(LightRecord {
        colour,
        row: (row * 100.0).round() / 100.0,
        green_px: lamps.green,
        warm_px: lamps.warm,
        ..unlit
    })
}

/// Bright green and bright warm (red, orange, yellow) pixels in a traffic-light crop, with
/// the sum of their row numbers to find where the lit lamp sits.
#[derive(Default)]
struct LampPixels {
    green: u64,
    green_rows: u64,
    warm: u64,
    warm_rows: u64,
}

impl LampPixels {
    /// Count lit pixels in a packed HSV crop of the given width (OpenCV hue runs 0 to 180).
    fn count(hsv: &[u8], width: usize) -> Self {
        let mut lamps = Self::default();

        for (index, &[hue, saturation, value]) in hsv
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            let row = (index / width) as u64;
            let lit = value >= 150 && saturation >= 70;
            let green = u64::from(lit && (35..=100).contains(&hue));
            let warm = u64::from(lit && !(35..160).contains(&hue));

            lamps.green += green;
            lamps.green_rows += green * row;
            lamps.warm += warm;
            lamps.warm_rows += warm * row;
        }

        lamps
    }

    /// A tie goes to green, as in the first version of the rule.
    fn green_wins(&self) -> bool {
        self.green >= self.warm
    }

    /// Pixel count and row sum of whichever lamp colour has more lit pixels.
    fn brighter(&self) -> (u64, u64) {
        if self.green_wins() {
            (self.green, self.green_rows)
        } else {
            (self.warm, self.warm_rows)
        }
    }
}
