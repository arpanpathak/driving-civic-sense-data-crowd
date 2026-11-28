//! Print every stop where the car waited on a green light that then turned red.
//!
//! Reads the scan files written by `scan` and prints one JSON line per event.
//!
//! Usage: find_events SCAN.jsonl [SCAN.jsonl ...] > events.jsonl

use traffic_light_scan::error::ScanError;
use traffic_light_scan::events::{drives, load_samples, stops, waited_on_green};

fn main() -> Result<(), ScanError> {
    let paths: Vec<String> = std::env::args().skip(1).collect();

    if paths.is_empty() {
        return Err(ScanError::Usage("find_events SCAN.jsonl [SCAN.jsonl ...]"));
    }

    let samples = load_samples(&paths)?;
    eprintln!("{} samples", samples.len());

    let all_stops = drives(&samples)
        .into_iter()
        .flat_map(stops);

    for event in all_stops.filter_map(waited_on_green) {
        println!("{}", serde_json::to_string(&event)?);
    }

    Ok(())
}
