# traffic_light_scan

Finds dashcam clips where the car waited on a green light and the light turned red before
the car moved.

## How it works

1. **Read single keyframes.** The SD card reads about 6 MB/s, so reading all 426 GB would
   take about 20 hours. Keyframes come once a second at a nearly constant byte rate, so
   `scan` jumps to the expected offset of one keyframe every few seconds. It reads about
   1 MB of MPEG-TS there and decodes only that keyframe with FFmpeg.
2. **Find traffic lights.** YOLO11n (COCO class 9) runs on the GPU through OpenCV DNN with
   CUDA in FP16, at 1920x1088.
3. **Tell which lamp is lit.** Green is found by hue. The camera overexposes red LEDs into
   orange, so red and yellow are told apart by where the lit lamp sits in the housing:
   red at the top, yellow in the middle.
4. **Tell whether the car stands still.** Corners in the scene are tracked with
   Lucas-Kanade optical flow from one sample to the next. If at least half moved less than
   1.5 px, the car is standing still.
5. **Find the event.** `find_events` joins the clips into drives and the samples into
   stops. It follows each signal head by its place in the frame, and reports a head that
   shows green at least twice and later red, all inside one stop.

## Build

Needs OpenCV 4.10 with CUDA and FFmpeg 4.4 development libraries (both on this Jetson).
`.cargo/config.toml` points bindgen at libclang.

```sh
cargo build --release
```

## Run

```sh
# Scan; one sample every 5 seconds. Rerun the same command to resume after a stop.
./target/release/scan /media/jetson/CarDVR-Q4/VIDEO_F front.jsonl 5

# Events, one JSON line each.
./target/release/find_events front.jsonl > events.jsonl

# Contact sheet of the event on line 0, with a zoom on the signal head that changed.
./target/release/event_sheet /media/jetson/CarDVR-Q4/VIDEO_F events.jsonl 0 event0.jpg
```

## Model

`weights/yolo11n_1088x1920.onnx` is not in git (Ultralytics weights are AGPL-3.0). It is the
COCO-trained `yolo11n.pt`, exported once with
`yolo export model=yolo11n.pt format=onnx imgsz=1088,1920 opset=12 simplify=True`.
OpenCV 4.10 cannot fuse the layers of YOLO11's attention block, so `Detector::load` turns
layer fusion off.

## Demo video

`demo_video` renders the 10 March 15:13 event as an annotated 1080p video. Two `ffmpeg`
processes decode the two clips and encode the result, and raw BGR frames pass through
pipes. In between, the Rust code runs YOLO11n on every frame (lights, vehicles, people),
follows each box from frame to frame so it glides, runs optical flow every half second,
applies the rule "on green, enter only when the far side has room", and draws the panel,
boxes and banner with DejaVu Sans through OpenCV FreeType. The dashcam's date stamp is
replaced with the date of the render. It takes about 5 minutes.

```sh
./target/release/demo_video 2024031015125914_f.ts 2024031015135914_f.ts \
    demo_20240310_151339_civic_sense.mp4
```
