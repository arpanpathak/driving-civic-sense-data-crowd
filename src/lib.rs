//! Find dashcam clips where the car waited on a green light that then turned red.
//!
//! - [`transport_stream`] pulls single keyframes out of the dashcam's MPEG-TS files without
//!   reading the bytes in between, because the SD card only reads about 6 MB/s.
//! - [`keyframes`] decodes those keyframes into images.
//! - [`motion`] tells whether the car stood still between two samples.
//! - [`lights`] finds traffic lights and which lamp is lit.
//! - [`record`] is the JSON line written for each sample.
//! - [`events`] joins the samples into stops and finds the green-then-red pattern.

pub mod error;
pub mod events;
pub mod keyframes;
pub mod lights;
pub mod motion;
pub mod record;
pub mod transport_stream;
