//! Reading single HEVC keyframes out of the dashcam's MPEG transport stream.
//!
//! A clip is a run of 188-byte TS packets. The video sits on one packet id (PID), which
//! differs between firmware versions. A keyframe comes once per second and its first PES
//! packet starts with an HEVC VPS. The bit rate is close to constant, so the byte offset of
//! any second can be estimated, and only about a megabyte around it has to be read.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::error::ScanError;

/// Size of one transport-stream packet.
pub const PACKET_SIZE: usize = 188;

/// HEVC NAL type of the video parameter set, which every keyframe repeats.
const HEVC_VPS: u8 = 32;

/// NAL types below this are ordinary (non-keyframe) picture slices.
const HEVC_FIRST_IRAP: u8 = 16;

/// The first bytes of a PES packet that carries video.
const PES_VIDEO_START: [u8; 4] = [0, 0, 1, 0xE0];

/// PES time stamps count a 90 kHz clock.
const PTS_CLOCK: f64 = 90_000.0;

/// How far before the estimated offset to start reading, because the estimate drifts.
const READ_BEFORE_ESTIMATE: i64 = 300_000;

/// How much to read at a time while looking for a whole keyframe.
const READ_CHUNK: u64 = 1_000_000;

/// How many chunks to read before giving up on one keyframe.
const MAX_READS: usize = 5;

/// One PES packet start on the video PID.
#[derive(Clone, Copy, Debug)]
pub struct Pes {
    /// Byte offset of its TS packet in the file.
    pub offset: u64,

    /// HEVC NAL type of the first NAL unit, if the payload shows one.
    pub first_nal_type: Option<u8>,

    /// Presentation time stamp in seconds.
    pub pts_seconds: f64,
}

impl Pes {
    /// A keyframe's first PES carries the VPS.
    fn opens_keyframe(&self) -> bool {
        self.first_nal_type == Some(HEVC_VPS)
    }

    /// A PES that starts an ordinary frame, which marks the end of the keyframe before it.
    /// A PES with no readable NAL type counts as one too, so a keyframe always has an end.
    fn opens_ordinary_frame(&self) -> bool {
        self.first_nal_type
            .is_none_or(|nal_type| nal_type < HEVC_FIRST_IRAP)
    }
}

/// Which PID carries the video in a clip, and the time stamp of its first frame.
#[derive(Clone, Copy, Debug)]
pub struct ClipStart {
    /// Packet id of the video stream.
    pub video_pid: u16,

    /// PTS of the first video frame, so sample times count from the start of the clip.
    pub first_pts: f64,
}

/// One 188-byte TS packet.
struct Packet<'a> {
    bytes: &'a [u8; PACKET_SIZE],
}

impl<'a> Packet<'a> {
    /// The stream this packet belongs to.
    fn pid(&self) -> u16 {
        (u16::from(self.bytes[1] & 0x1F) << 8) | u16::from(self.bytes[2])
    }

    /// Whether a new PES packet starts in this TS packet.
    fn starts_unit(&self) -> bool {
        self.bytes[1] & 0x40 != 0
    }

    /// The payload bytes, skipping any adaptation field.
    fn payload(&self) -> &'a [u8] {
        let has_adaptation_field = self.bytes[3] & 0x20 != 0;
        let start = if has_adaptation_field {
            5 + usize::from(self.bytes[4])
        } else {
            4
        };

        self.bytes
            .get(start..)
            .unwrap_or_default()
    }
}

/// The TS packets in a chunk, each with its offset from the start of the chunk.
fn packets(chunk: &[u8]) -> impl Iterator<Item = (usize, Packet<'_>)> {
    chunk
        .as_chunks::<PACKET_SIZE>()
        .0
        .iter()
        .enumerate()
        .map(|(index, bytes)| (index * PACKET_SIZE, Packet { bytes }))
}

/// The elementary-stream bytes that follow a PES header.
fn after_pes_header(payload: &[u8]) -> &[u8] {
    let header_length = payload
        .get(8)
        .map_or(0, |&length| usize::from(length));

    payload
        .get(9 + header_length..)
        .unwrap_or_default()
}

/// HEVC NAL type of the first NAL unit in the first 8 bytes after the PES header.
fn first_nal_type(payload: &[u8]) -> Option<u8> {
    let elementary = after_pes_header(payload);
    let head = &elementary[..elementary.len().min(8)];
    let start = head
        .windows(3)
        .position(|window| window == [0, 0, 1])?;

    head.get(start + 3)
        .map(|&byte| (byte >> 1) & 0x3F)
}

/// Presentation time stamp from a PES header, in seconds.
fn pts_seconds(payload: &[u8]) -> f64 {
    let Some(&[p0, p1, p2, p3, p4]) = payload.get(9..14) else {
        return 0.0;
    };

    let pts = (u64::from(p0 >> 1) & 7) << 30
        | u64::from(p1) << 22
        | u64::from(p2 >> 1) << 15
        | u64::from(p3) << 7
        | u64::from(p4 >> 1);

    pts as f64 / PTS_CLOCK
}

/// Every PES start on the video PID in a chunk that begins at `chunk_offset` in the file.
fn video_pes_starts(chunk: &[u8], chunk_offset: u64, video_pid: u16) -> Vec<Pes> {
    packets(chunk)
        .filter(|(_, packet)| packet.pid() == video_pid && packet.starts_unit())
        .map(|(offset, packet)| Pes {
            offset: chunk_offset + offset as u64,
            first_nal_type: first_nal_type(packet.payload()),
            pts_seconds: pts_seconds(packet.payload()),
        })
        .collect()
}

/// The first PES that opens a keyframe, and the offset where the next ordinary frame starts.
///
/// One keyframe can span two PES packets (parameter sets, then the picture), so it ends at
/// the next ordinary frame rather than at the next PES.
fn keyframe_span(starts: &[Pes]) -> Option<(Pes, u64)> {
    let index = starts
        .iter()
        .position(Pes::opens_keyframe)?;
    let next_frame = starts[index + 1..]
        .iter()
        .find(|pes| pes.opens_ordinary_frame())?;

    Some((starts[index], next_frame.offset))
}

/// The HEVC bytes of the video PID in a run of TS packets, PES headers removed.
fn elementary_stream(chunk: &[u8], video_pid: u16) -> Vec<u8> {
    let mut hevc = Vec::new();

    for (_, packet) in packets(chunk).filter(|(_, packet)| packet.pid() == video_pid) {
        let payload = packet.payload();
        let bytes = if packet.starts_unit() {
            after_pes_header(payload)
        } else {
            payload
        };
        hevc.extend_from_slice(bytes);
    }

    hevc
}

/// Find the video PID from the first PES that opens with an HEVC VPS.
pub fn clip_start(file: &mut File) -> Result<Option<ClipStart>, ScanError> {
    let mut chunk = Vec::new();
    file.seek(SeekFrom::Start(0))?;
    file.by_ref()
        .take(READ_CHUNK)
        .read_to_end(&mut chunk)?;

    let start = packets(&chunk).find(|(_, packet)| {
        let payload = packet.payload();
        payload.starts_with(&PES_VIDEO_START) && first_nal_type(payload) == Some(HEVC_VPS)
    });

    Ok(start.map(|(_, packet)| ClipStart {
        video_pid: packet.pid(),
        first_pts: pts_seconds(packet.payload()),
    }))
}

/// The HEVC bytes of the first keyframe after an estimated byte offset.
///
/// Reads one chunk at a time, up to MAX_READS, until a whole keyframe is in hand.
pub fn keyframe_bytes(
    file: &mut File,
    estimate: i64,
    video_pid: u16,
) -> Result<Option<(Pes, Vec<u8>)>, ScanError> {
    let start =
        (estimate - READ_BEFORE_ESTIMATE).max(0) as u64 / PACKET_SIZE as u64 * PACKET_SIZE as u64;
    let mut chunk = Vec::new();
    file.seek(SeekFrom::Start(start))?;

    for _attempt in 0..MAX_READS {
        file.by_ref()
            .take(READ_CHUNK)
            .read_to_end(&mut chunk)?;

        let Some((keyframe, end)) = keyframe_span(&video_pes_starts(&chunk, start, video_pid))
        else {
            continue;
        };

        let span = &chunk[(keyframe.offset - start) as usize..(end - start) as usize];

        return Ok(Some((keyframe, elementary_stream(span, video_pid))));
    }

    Ok(None)
}
