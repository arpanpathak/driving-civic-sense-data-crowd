<div align="center">

# CivicSense Data Pack

**Training schemas, dataset aggregators, Rust validators, and field-validation ground truth for [CivicSense](https://github.com/arpanpathak/driving-civicsense-vision-model).**

[![CI](https://img.shields.io/github/actions/workflow/status/arpanpathak/driving-civic-sense-data-crowd/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/arpanpathak/driving-civic-sense-data-crowd/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-3da639?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.96+-000000?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![YOLO v8/v11](https://img.shields.io/badge/Format-YOLO%207--Class-005ced?style=for-the-badge&logo=onnx&logoColor=white)](#the-7-class-vocabulary)
[![CivicSense](https://img.shields.io/badge/Ecosystem-CivicSense-14508c?style=for-the-badge&logo=github&logoColor=white)](https://github.com/arpanpathak/driving-civicsense-vision-model)

</div>

---

## Overview

The CivicSense perception and safety stack relies on two distinct data contracts:

1. **Perception training datasets:** Normalized 7-class YOLO bounding-box labels consumed by `civicsense train prepare` to train YOLOv8n / YOLO11n edge detectors.
2. **Field-validation ground truth:** Synchronized snapshots combining ego telemetry, object detections, traffic-signal phase, and annotated expected verdicts used to compute precision, recall, and false-positive/false-negative confusion matrices for the deterministic kinematic decision engine.

This repository serves as the single canonical home for both contracts. It intentionally stores **no raw images or video pixels in Git**; instead, it ships strict Rust validators, reproducible public-dataset aggregation scripts (COCO 2017, BDD100K, UA-DETRAC, CARLA/SUMO), schema specifications, and a seed field-validation manifest under a permissive MIT license.

---

## Data Pipelines

### Training Data Aggregation

Upstream public datasets, simulator captures, and field annotations pass through category mapping and strict Rust schema validation before entering the `datasets/training/` layout consumed by the training pipeline:

<p align="center">
  <img src="assets/training-pipeline.svg" alt="CivicSense training data aggregation and validation pipeline" width="820"/>
</p>

### Target Detector Architecture (YOLOv8n)

Aggregated labels train an anchor-free YOLOv8n detector (`imgsz=640`): a C2f backbone (stage repeats `3/6/6/3`, channels `16` to `256`), SPPF pooling, a PAN multi-scale neck, and three decoupled detection heads predicting `4` box coordinates plus `7` class logits (`11` channels, no objectness branch) across `80×80`, `40×40`, and `20×20` grids (`8,400` predictions decoded by `AnchorGrid` in `src/detection/yolo.rs`).

<p align="center">
  <img src="assets/cnn-architecture.svg" alt="CivicSense YOLOv8n architecture: C2f backbone, SPPF, PAN neck, and three decoupled detection heads" width="900"/>
</p>

### Field-Validation Ground Truth

Each synchronized evaluation snapshot is replayed through the kinematic decision engine and scored against human-annotated outcomes to construct confusion matrices and measure alert latency:

<p align="center">
  <img src="assets/validation-pipeline.svg" alt="Field-validation scoring pipeline" width="820"/>
</p>

<p align="center">
  <img src="assets/ground-truth-pipeline.svg" alt="Ground-truth manifest validation pipeline" width="820"/>
</p>

---

## The 7-Class Vocabulary

Class identifiers must remain identical to `ModelConfig::classes` in the parent repository's `src/config.rs` and `configs/dataset.yaml`. Both `civicsense_data_pack::classes::CLASS_NAMES` (Rust) and `civicsense_datapack.schema.CIVICSENSE_CLASSES` (Python) enforce this table; validators reject any `class_id` outside `0..7`.

| `class_id` | Class Name | Description |
| :--- | :--- | :--- |
| `0` | `stop_sign` | Regulatory stop sign |
| `1` | `traffic_light` | Traffic signal head (red, yellow, green) |
| `2` | `crosswalk` | Pedestrian crossing markings |
| `3` | `vehicle` | Passenger car, motorcycle, or light vehicle |
| `4` | `truck` | Heavy commercial truck |
| `5` | `bus` | Transit or coach bus |
| `6` | `intersection_zone` | Junction box region evaluated for occupancy |

---

## Repository Layout

```text
driving-civic-sense-data-crowd/
├── Cargo.toml                       # Rust validator crate and CLI
├── src/
│   ├── classes.rs                   # Canonical 7-class vocabulary
│   ├── yolo.rs                      # YOLO .txt label parser and bounds validator
│   ├── dataset.rs                   # images/ <-> labels/ split integrity validator
│   ├── ground_truth.rs              # Field-validation JSON schema and batch validator
│   └── bin/civicsense-data.rs       # CLI entry point
├── python/civicsense_datapack/      # Public dataset aggregation scripts
│   ├── schema.py
│   ├── aggregate_coco.py
│   └── aggregate_bdd100k.py
├── scripts/download_public.sh       # Opt-in public archive fetcher
├── assets/                          # Pipeline and CNN architecture SVG diagrams
├── validation/ground-truth/
│   └── manifest.json                # Seed field-validation ground-truth records
├── datasets/training/               # Target YOLO split layout (gitkeep only)
├── docs/DATA_LICENSES.md            # Upstream dataset license obligations
└── Makefile
```

---

## Quick Start

### 1. Run Validator Tests and Lints

Requires Rust 1.96+:

```bash
make validate      # cargo test (unit, doc, and integration tests)
make lint          # cargo clippy -- -D warnings && cargo fmt --check
```

### 2. Validate Datasets and Ground-Truth Manifests

```bash
# Validate a full YOLO training split
cargo run --bin civicsense-data -- training datasets/training

# Validate a single YOLO label file
cargo run --bin civicsense-data -- labels frame_000042.txt

# Validate field-validation ground-truth records
cargo run --bin civicsense-data -- ground-truth validation/ground-truth/manifest.json
```

### 3. Aggregate Public Datasets

```bash
make download

# Or invoke the COCO aggregator explicitly:
cd python
PYTHONPATH=. python3 -m civicsense_datapack.aggregate_coco \
    --coco-ann ../data/raw/coco_annotations/annotations/instances_train2017.json \
    --coco-images ../data/raw/coco_images \
    --out ../datasets/training \
    --split train
```

> **Note:** Large image archives are opt-in. Run `./scripts/download_public.sh --images` to fetch the ~19 GB COCO 2017 dataset after reviewing [`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md).

---

## Ground-Truth Schema

Each entry in `validation/ground-truth/manifest.json` maps 1:1 onto the kinematic engine's inputs alongside the verified road outcome (Section VI of the CivicSense paper):

```jsonc
{
  "id": "gt_seed_002_yellow_dilemma",
  "scenario": "Oak & 1st, dilemma-zone approach",
  "mode": "simulator",                 // manual | v2i | simulator
  "light": "yellow",                   // red | yellow | green | unknown
  "time_to_red": 2.4,
  "outcome": "blocked",                // stopped | cleared | blocked
  "expected_level": "critical",        // safe | caution | warning | critical
  "ego": { "speed": 14.0, "distance_to_stop_line": 25.0 },
  "detections": []
}
```

Seed records cover the five canonical scenarios: `green_clear` (`safe`), `yellow_dilemma` (`critical`), `red_stop` (`critical`), `lead_blocking` (`warning`), and `cutin_right` (`warning`).

---

## Public Dataset Sources

| Dataset | Mapped Categories | Aggregator Script | Upstream License |
| :--- | :--- | :--- | :--- |
| **COCO 2017** | `car`, `motorcycle`, `bus`, `truck`, `traffic light`, `stop sign` | `aggregate_coco.py` | CC BY 4.0 |
| **BDD100K** | `car`, `bus`, `truck`, `other vehicle`, `traffic light`, `stop sign` | `aggregate_bdd100k.py` | CC BY-NC-SA 4.0 |
| **UA-DETRAC** | Dense urban vehicles | Follows COCO/BDD pattern | Research request |
| **CARLA / SUMO** | Synthetic ground-truth snapshots | Field record generator | Per-project |

Each aggregator maps upstream labels into the 7-class vocabulary, discards images lacking any target class, writes normalized YOLO `.txt` annotations, and verifies the resulting split with `civicsense-data`.

---

## Continuous Integration & Contributing

Every push to `main` runs `cargo build`, `cargo test`, `cargo clippy -- -D warnings`, `cargo fmt --check`, and Python schema tests. Before opening a pull request, verify locally:

```bash
make validate && make lint && PYTHONPATH=python python3 python/tests/test_schema.py
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## License

- **Code, schemas, and validators:** Licensed under **MIT** ([`LICENSE`](LICENSE)).
- **Upstream datasets:** Not redistributed by this repository; each upstream corpus retains its original license. Review [`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md) before redistributing derived datasets.
