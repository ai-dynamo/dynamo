// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routing size of an image after its EXIF orientation, read three ways:
//!
//! - `with_the_crate`: `dynamo-multimodal` reads the stored size and the
//!   orientation (`dimensions_exif_transposed_with`), from the EXIF data that
//!   Pillow reads (`ExifSources::Pillow`). The dimension policy that turns
//!   the size stands for a vLLM worker that gets the image URL, and that
//!   worker loads the image with Pillow.
//! - `in_house`: the `image` crate's decoder reports the orientation, and a
//!   reader of this crate finds a WebP `EXIF` chunk in place.
//! - `as_vllm_rs`: the crate call under `ExifSources::VllmRs`, which is the
//!   EXIF data of the `image` crate's decoders.
//!
//! `with_the_crate` is the routing path. `in_house` was the routing path
//! before it, and is kept here as the reference.
//!
//! The tests run them over generated files and over prefixes of them, as the
//! ranged fetches of the dimension probe see them, and compare what the
//! probe does next: use a size, fetch more, or give up.
//!
//! `as_vllm_rs` and `in_house` agree on every file but a JPEG whose header
//! the `image` crate's decoder refuses and a TIFF Orientation tag that it
//! cannot read, so the crate call alone changes nothing else.
//! `with_the_crate` and `in_house` also differ where Pillow reads other EXIF
//! data than the `image` crate, or an orientation in an XMP packet. `PILLOW`
//! lists those files, with the size that Pillow gives for each.

use std::io::{Cursor, Write as _};
use std::sync::LazyLock;

use anyhow::Result;
use dynamo_multimodal::image::decode::{
    ExifOptions, ExifSources, dimensions, dimensions_exif_transposed_with,
};
use image::{ExtendedColorType, ImageEncoder, ImageFormat};

use crate::{OpenAIPreprocessor, RoutingImageDimensionPolicy};

/// The bytes that the first and the second ranged fetch ask for.
const SMALL_FETCH: usize = 4 * 1024;
const LARGE_FETCH: usize = 64 * 1024;

/// `(width, height)` of `bytes` after the EXIF orientation, or an error.
type Read = fn(&[u8], bool) -> Result<(u32, u32)>;

/// The routing path.
fn with_the_crate(bytes: &[u8], last_attempt: bool) -> Result<(u32, u32)> {
    OpenAIPreprocessor::dimensions_from_image_bytes(
        bytes,
        RoutingImageDimensionPolicy::ExifTransposed,
        last_attempt,
    )
}

/// The routing path before it took the orientation from `dynamo-multimodal`:
/// the stored size from `dynamo-multimodal`, the orientation from the `image`
/// crate's decoder, which had to accept the header. An orientation that
/// cannot be read is an error until the last attempt.
fn in_house(bytes: &[u8], last_attempt: bool) -> Result<(u32, u32)> {
    use image::{ImageDecoder, ImageReader, metadata::Orientation};

    let (height, width) = dimensions(bytes)?;
    let (width, height) = (u32::try_from(width)?, u32::try_from(height)?);
    let format = image::guess_format(bytes)?;
    let exif = if format == ImageFormat::WebP {
        webp_orientation(bytes)
    } else {
        ImageReader::with_format(Cursor::new(bytes), format)
            .into_decoder()?
            .orientation()
            .map_err(Into::into)
    };
    let orientation = match exif {
        Ok(orientation) => orientation,
        Err(_) if last_attempt => Orientation::NoTransforms,
        Err(error) => return Err(error),
    };
    let swaps_axes = matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    );
    Ok(if swaps_axes {
        (height, width)
    } else {
        (width, height)
    })
}

/// The orientation of the `EXIF` chunk that image-webp records, as the
/// in-house reader read it: in place, among the chunks after `VP8X` up to
/// the end of that chunk plus the RIFF size minus 12. Errs when `bytes` end
/// inside the chunk.
pub(crate) fn webp_orientation(bytes: &[u8]) -> Result<image::metadata::Orientation> {
    use anyhow::Context as _;
    use image::metadata::Orientation;

    let le32 = |at: usize| {
        let b = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let exif = || -> Result<Option<&[u8]>> {
        if bytes.get(12..16) != Some(b"VP8X".as_slice()) {
            return Ok(None);
        }
        let (Some(vp8x_size), Some(riff_size)) = (le32(16), le32(4)) else {
            return Ok(None);
        };
        let mut offset = 20 + vp8x_size.next_multiple_of(2);
        let end = offset + riff_size.saturating_sub(12);
        while offset < end {
            let Some(size) = le32(offset + 4) else {
                return Ok(None);
            };
            if bytes.get(offset..offset + 4) == Some(b"EXIF".as_slice()) {
                return bytes
                    .get(offset + 8..offset + 8 + size)
                    .map(Some)
                    .context("image ends inside its WebP EXIF chunk");
            }
            offset += 8 + size.next_multiple_of(2);
        }
        Ok(None)
    };
    Ok(exif()?
        .and_then(Orientation::from_exif_chunk)
        .unwrap_or(Orientation::NoTransforms))
}

/// The crate call under `sources`, as the routing path uses it: EXIF that
/// cannot be read, and an EXIF block that the prefix cuts off, are errors
/// before the last attempt and give the stored size on it.
fn crate_read(bytes: &[u8], last_attempt: bool, sources: ExifSources) -> Result<(u32, u32)> {
    let mut options = ExifOptions::default();
    options.sources = sources;
    options.ignore_unreadable = last_attempt;
    let size = dimensions_exif_transposed_with(bytes, &options)?;
    anyhow::ensure!(
        last_attempt || !size.exif_cut_off,
        "image ends inside its EXIF data"
    );
    Ok((u32::try_from(size.width)?, u32::try_from(size.height)?))
}

/// The crate call with the EXIF data of the `image` crate's decoders.
fn as_vllm_rs(bytes: &[u8], last_attempt: bool) -> Result<(u32, u32)> {
    crate_read(bytes, last_attempt, ExifSources::VllmRs)
}

/// What the dimension fetch does with the result of one read.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Outcome {
    /// `(width, height)` goes to the token planner.
    Size(u32, u32),
    /// An error before the last attempt: its text is dropped and the 64 KiB
    /// fetch follows.
    FetchMore,
    /// An error on the last attempt: the image has no routing size. The text
    /// goes into the error that the dimension cache keeps.
    GiveUp(String),
}

fn outcome(result: Result<(u32, u32)>, last_attempt: bool) -> Outcome {
    match result {
        Ok((width, height)) => Outcome::Size(width, height),
        Err(_) if !last_attempt => Outcome::FetchMore,
        Err(error) => {
            // The failure class: a skipped image, never a rejected request.
            assert!(!crate::media::is_policy_rejection(&error), "{error:#}");
            Outcome::GiveUp(error.to_string())
        }
    }
}

fn size((width, height): (u32, u32)) -> Outcome {
    Outcome::Size(width, height)
}

/// An inline `data:` image: one read of the whole payload.
fn inline(read: Read, file: &[u8]) -> Outcome {
    outcome(read(file, true), true)
}

/// An image served over HTTP: the number of ranged fetches, and the outcome.
fn fetched(read: Read, file: &[u8]) -> (u8, Outcome) {
    let first = &file[..file.len().min(SMALL_FETCH)];
    match outcome(read(first, false), false) {
        Outcome::FetchMore => {
            let second = &file[..file.len().min(LARGE_FETCH)];
            (2, outcome(read(second, true), true))
        }
        done => (1, done),
    }
}

// Generated files.

fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x1234_5678u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// A TIFF block whose one directory entry is the orientation tag.
fn exif(orientation: u16, big_endian: bool) -> Vec<u8> {
    let short = |value: u16| {
        if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        }
    };
    let long = |value: u32| {
        if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        }
    };
    let mut block = if big_endian {
        b"MM\0\x2a".to_vec()
    } else {
        b"II\x2a\0".to_vec()
    };
    // The directory is at offset 8. Its one entry: the tag, type SHORT,
    // one value, the value. No next directory.
    block.extend(long(8));
    block.extend(short(1));
    block.extend(short(0x0112));
    block.extend(short(3));
    block.extend(long(1));
    block.extend(short(orientation));
    block.extend([0; 6]);
    block
}

/// `exif(6, false)` with zeros after it, `len` bytes in all.
fn padded_exif(len: usize) -> Vec<u8> {
    let mut block = exif(6, false);
    block.resize(len, 0);
    block
}

/// A JPEG segment: its marker and its payload.
type Segment<'a> = (u8, &'a [u8]);
/// A PNG or RIFF chunk: its name and its data.
type Chunk<'a> = (&'a [u8; 4], &'a [u8]);

const WEBP_EXIF_FLAG: u8 = 0x08;
const WEBP_XMP_FLAG: u8 = 0x04;

/// Noise of one size in the three formats that carry EXIF blocks.
struct Base {
    stored: (u32, u32),
    jpeg: Vec<u8>,
    png: Vec<u8>,
    /// The `VP8L` chunk of a lossless WebP.
    webp_image: Vec<u8>,
}

/// Small files: every prefix length is probed.
static TINY: LazyLock<Base> = LazyLock::new(|| Base::new(16, 8));
/// Files whose pixels alone are longer than the 64 KiB fetch.
static LARGE: LazyLock<Base> = LazyLock::new(|| Base::new(256, 192));

impl Base {
    fn new(width: u32, height: u32) -> Self {
        let pixels = noise((width * height * 3) as usize);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100)
            .encode(&pixels, width, height, ExtendedColorType::Rgb8)
            .unwrap();
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(&pixels, width, height, ExtendedColorType::Rgb8)
            .unwrap();
        let mut webp = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut webp)
            .write_image(&pixels, width, height, ExtendedColorType::Rgb8)
            .unwrap();
        assert_eq!(&webp[12..16], b"VP8L");
        Self {
            stored: (width, height),
            jpeg,
            png,
            webp_image: webp[12..].to_vec(),
        }
    }

    fn turned(&self) -> (u32, u32) {
        (self.stored.1, self.stored.0)
    }

    /// The JPEG with a segment per `(marker, payload)` after its start marker.
    fn jpeg_with(&self, segments: &[Segment]) -> Vec<u8> {
        let mut bytes = self.jpeg[..2].to_vec();
        for (marker, payload) in segments {
            bytes.extend(jpeg_segment(*marker, payload));
        }
        bytes.extend(&self.jpeg[2..]);
        bytes
    }

    /// The JPEG with `inserted` at `offset`.
    fn jpeg_with_bytes_at(&self, offset: usize, inserted: &[u8]) -> Vec<u8> {
        [&self.jpeg[..offset], inserted, &self.jpeg[offset..]].concat()
    }

    /// The PNG with chunks after its header chunk and after its pixel data.
    fn png_with(&self, before_pixels: &[Chunk], after_pixels: &[Chunk]) -> Vec<u8> {
        const HEADER_END: usize = 33;
        let end_chunk = self.png.len() - 12;
        let mut bytes = self.png[..HEADER_END].to_vec();
        for (kind, data) in before_pixels {
            bytes.extend(png_chunk(kind, data));
        }
        bytes.extend(&self.png[HEADER_END..end_chunk]);
        for (kind, data) in after_pixels {
            bytes.extend(png_chunk(kind, data));
        }
        bytes.extend(&self.png[end_chunk..]);
        bytes
    }

    /// An extended WebP: the `VP8X` chunk with `flags`, the chunks of
    /// `before`, the image chunk, the chunks of `after`.
    fn webp(&self, flags: u8, before: &[Chunk], after: &[Chunk]) -> Vec<u8> {
        let (width, height) = self.stored;
        let mut header = vec![flags, 0, 0, 0];
        header.extend(&(width - 1).to_le_bytes()[..3]);
        header.extend(&(height - 1).to_le_bytes()[..3]);
        let mut body = b"WEBP".to_vec();
        body.extend(riff_chunk(b"VP8X", &header));
        for (kind, data) in before {
            body.extend(riff_chunk(kind, data));
        }
        body.extend(&self.webp_image);
        for (kind, data) in after {
            body.extend(riff_chunk(kind, data));
        }
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((body.len() as u32).to_le_bytes());
        bytes.extend(body);
        bytes
    }

    /// The WebP that the `image` crate's encoder writes: the EXIF chunk
    /// follows the image chunk, and the header flags it.
    fn webp_exif_last(&self, exif: &[u8]) -> Vec<u8> {
        self.webp(WEBP_EXIF_FLAG, &[], &[(b"EXIF", exif)])
    }

    fn webp_exif_first(&self, exif: &[u8]) -> Vec<u8> {
        self.webp(WEBP_EXIF_FLAG, &[(b"EXIF", exif)], &[])
    }

    /// An uncompressed gray TIFF with its directory before the pixels, and
    /// the Orientation tag when given, as `(type, value)`.
    fn tiff(&self, orientation: Option<(u16, u32)>, big_endian: bool) -> Vec<u8> {
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        let (width, height) = self.stored;
        let mut entries = vec![
            (256u16, LONG, width),
            (257, LONG, height),
            (258, SHORT, 8),
            (259, SHORT, 1),
            (262, SHORT, 1),
            (273, LONG, 0),
        ];
        if let Some((kind, value)) = orientation {
            entries.push((274, kind, value));
        }
        entries.extend([
            (277, SHORT, 1),
            (278, LONG, height),
            (279, LONG, width * height),
        ]);
        // The strip offset: the pixels follow the directory.
        entries[5].2 = 8 + 2 + 12 * entries.len() as u32 + 4;

        let short = |value: u16| {
            if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            }
        };
        let long = |value: u32| {
            if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            }
        };
        let mut bytes = if big_endian {
            b"MM\0\x2a".to_vec()
        } else {
            b"II\x2a\0".to_vec()
        };
        bytes.extend(long(8));
        bytes.extend(short(entries.len() as u16));
        for (tag, kind, value) in entries {
            bytes.extend(short(tag));
            bytes.extend(short(kind));
            bytes.extend(long(1));
            if kind == SHORT {
                bytes.extend(short(value as u16));
                bytes.extend([0, 0]);
            } else {
                bytes.extend(long(value));
            }
        }
        bytes.extend([0; 4]);
        bytes.extend(noise((width * height) as usize));
        bytes
    }

    /// The noise as the `image` crate's encoder of `format` writes it.
    fn encoded(&self, format: ImageFormat) -> Vec<u8> {
        let (width, height) = self.stored;
        let pixels = image::RgbImage::from_raw(width, height, noise((width * height * 3) as usize));
        let mut bytes = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(pixels.unwrap())
            .write_to(&mut bytes, format)
            .unwrap();
        bytes.into_inner()
    }
}

fn jpeg_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut segment = vec![0xFF, marker];
    segment.extend(((payload.len() + 2) as u16).to_be_bytes());
    segment.extend(payload);
    segment
}

/// The payload of a JPEG APP1 segment that holds `exif`.
fn jpeg_exif(exif: &[u8]) -> Vec<u8> {
    [b"Exif\0\0".as_slice(), exif].concat()
}

/// The offset of the first `marker` of `jpeg`.
fn jpeg_marker(jpeg: &[u8], marker: u8) -> usize {
    jpeg.windows(2)
        .position(|pair| pair == [0xFF, marker])
        .unwrap()
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
    chunk.extend(kind);
    chunk.extend(data);
    chunk.extend(crc.sum().to_be_bytes());
    chunk
}

/// `png` with the checksum of each chunk set right, so that a changed byte
/// reaches the reader of the chunk.
fn png_with_checksums(mut png: Vec<u8>) -> Vec<u8> {
    let mut chunk = 8;
    while let Some(len) = png.get(chunk..chunk + 4) {
        let len = u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let Some(end) = (chunk + 8)
            .checked_add(len)
            .filter(|end| end + 4 <= png.len())
        else {
            break;
        };
        let mut crc = flate2::Crc::new();
        crc.update(&png[chunk + 4..end]);
        png[end..end + 4].copy_from_slice(&crc.sum().to_be_bytes());
        chunk = end + 4;
    }
    png
}

/// The data of a PNG `tEXt` chunk.
fn png_text(keyword: &str, text: &str) -> Vec<u8> {
    [keyword.as_bytes(), b"\0", text.as_bytes()].concat()
}

/// The data of a PNG `zTXt` chunk.
fn png_compressed_text(keyword: &str, text: &str) -> Vec<u8> {
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(text.as_bytes()).unwrap();
    [keyword.as_bytes(), b"\0\0", &encoder.finish().unwrap()].concat()
}

/// The text of the `Raw profile type exif` chunk that ImageMagick writes.
fn png_raw_profile(exif: &[u8]) -> String {
    let hex: String = exif.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("\nexif\n{:8}\n{hex}\n", exif.len())
}

const RAW_PROFILE: &str = "Raw profile type exif";

/// An XMP packet that declares orientation 6.
const XMP: &str = concat!(
    r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">"#,
    r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">"#,
    r#"<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>"#,
    r#"</rdf:RDF></x:xmpmeta>"#,
);

/// The data of a PNG `iTXt` chunk that holds `XMP`.
fn png_xmp() -> Vec<u8> {
    [b"XML:com.adobe.xmp\0\0\0\0\0".as_slice(), XMP.as_bytes()].concat()
}

/// The payload of a JPEG APP1 segment that holds `XMP`.
fn jpeg_xmp() -> Vec<u8> {
    [b"http://ns.adobe.com/xap/1.0/\0".as_slice(), XMP.as_bytes()].concat()
}

fn riff_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut chunk = kind.to_vec();
    chunk.extend((data.len() as u32).to_le_bytes());
    chunk.extend(data);
    if data.len() % 2 == 1 {
        chunk.push(0);
    }
    chunk
}

/// A file of `lib/frontend/llm/tests/data/media`, which holds its bytes as base64.
macro_rules! media_fixture {
    ($name:literal) => {{
        use base64::Engine as _;
        const B64: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/",
            $name
        ));
        base64::engine::general_purpose::STANDARD
            .decode(B64.trim())
            .unwrap()
    }};
}

/// 16x8 JPEG files of the kinds that libjpeg-turbo reads and the `image`
/// crate's decoder refuses. The first five are the output of libjpeg-turbo's
/// `cjpeg` (3.1.0) for the same pixels: `-arithmetic`, `-arithmetic
/// -progressive`, `-lossless 1`, `-precision 12` and `-sample 3x1`. The last
/// is the base file with a DNL segment before its frame header.
fn jpeg_kinds() -> Vec<(&'static str, Vec<u8>)> {
    let base = &TINY.jpeg;
    vec![
        (
            "arithmetic coding",
            media_fixture!("arithmetic_16x8.jpg.b64"),
        ),
        (
            "progressive arithmetic coding",
            media_fixture!("arithmetic_progressive_16x8.jpg.b64"),
        ),
        ("lossless", media_fixture!("lossless_16x8.jpg.b64")),
        ("12-bit samples", media_fixture!("twelve_bit_16x8.jpg.b64")),
        ("3x1 sampling", media_fixture!("sampling_3x1_16x8.jpg.b64")),
        (
            "a DNL segment",
            [&base[..2], &jpeg_segment(0xDC, &[0, 8]), &base[2..]].concat(),
        ),
    ]
}

/// The size of the complete file after its EXIF orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    /// No orientation is read, or one that keeps the axes.
    Stored,
    /// Orientation 5 to 8 is read.
    Turned,
    /// No size: routing gives up, or Pillow refuses to open the file.
    NoSize,
}
use Expect::{NoSize, Stored, Turned};

struct Case {
    name: String,
    bytes: Vec<u8>,
    stored: (u32, u32),
    expect: Expect,
}

impl Case {
    fn assert_outcome(&self, outcome: &Outcome, expect: Expect) {
        let (width, height) = self.stored;
        let name = &self.name;
        match expect {
            Stored => assert_eq!(outcome, &Outcome::Size(width, height), "{name}"),
            Turned => assert_eq!(outcome, &Outcome::Size(height, width), "{name}"),
            NoSize => assert!(matches!(outcome, Outcome::GiveUp(_)), "{name}: {outcome:?}"),
        }
    }
}

const APP1: u8 = 0xE1;

/// Collects the cases of one `Base`.
struct Cases {
    base: &'static Base,
    label: &'static str,
    cases: Vec<Case>,
}

impl Cases {
    fn new(base: &'static Base, label: &'static str) -> Self {
        Self {
            base,
            label,
            cases: Vec::new(),
        }
    }

    fn add(&mut self, name: impl AsRef<str>, expect: Expect, bytes: Vec<u8>) {
        self.cases.push(Case {
            name: format!("{}{}", self.label, name.as_ref()),
            bytes,
            stored: self.base.stored,
            expect,
        });
    }

    fn jpeg(&mut self, name: &str, expect: Expect, segments: &[Segment]) {
        self.add(
            format!("jpeg, {name}"),
            expect,
            self.base.jpeg_with(segments),
        );
    }

    fn png(&mut self, name: &str, expect: Expect, before: &[Chunk], after: &[Chunk]) {
        let bytes = self.base.png_with(before, after);
        self.add(format!("png, {name}"), expect, bytes);
    }

    fn webp(&mut self, name: &str, expect: Expect, flags: u8, before: &[Chunk], after: &[Chunk]) {
        let bytes = self.base.webp(flags, before, after);
        self.add(format!("webp, {name}"), expect, bytes);
    }
}

/// Small complete files: what the EXIF block says, and where it is.
fn content_cases() -> Vec<Case> {
    use ImageFormat::{Bmp, Gif, Ico, Pnm, Qoi, Tiff, WebP};
    const FLAGGED: u8 = WEBP_EXIF_FLAG;
    let base = &*TINY;
    let mut cases = Cases::new(base, "");
    let (turn, flip) = (exif(6, false), exif(3, false));
    let (turn_app1, flip_app1, xmp_app1) = (jpeg_exif(&turn), jpeg_exif(&flip), jpeg_xmp());

    // Each orientation value, the two that are not valid (0 and 9), both byte orders.
    for tag in 0..=9u16 {
        for (order, big_endian) in [("II", false), ("MM", true)] {
            let block = exif(tag, big_endian);
            let expect = if (5..=8).contains(&tag) {
                Turned
            } else {
                Stored
            };
            let name = format!("orientation {tag} {order}");
            cases.jpeg(&name, expect, &[(APP1, &jpeg_exif(&block))]);
            cases.png(&name, expect, &[(b"eXIf", &block)], &[]);
            cases.webp(&name, expect, FLAGGED, &[], &[(b"EXIF", &block)]);
            let first = format!("exif first, {name}");
            cases.webp(&first, expect, FLAGGED, &[(b"EXIF", &block)], &[]);
            let tiff = base.tiff(Some((3, u32::from(tag))), big_endian);
            cases.add(format!("tiff, {name}"), expect, tiff);
        }
    }

    // Files with no EXIF, and formats that have none.
    cases.jpeg("no exif", Stored, &[]);
    cases.png("no exif", Stored, &[], &[]);
    cases.add("webp, simple format", Stored, base.encoded(WebP));
    cases.webp("extended, no exif", Stored, 0, &[], &[]);
    cases.add("tiff, no orientation", Stored, base.tiff(None, false));
    cases.add(
        "tiff, directory after the pixels",
        Stored,
        base.encoded(Tiff),
    );
    for (name, format) in [
        ("gif", Gif),
        ("bmp", Bmp),
        ("ico", Ico),
        ("pnm", Pnm),
        ("qoi", Qoi),
    ] {
        cases.add(name, Stored, base.encoded(format));
    }
    cases.add("not an image", NoSize, noise(5000));
    cases.add("no bytes", NoSize, Vec::new());

    // EXIF that cannot be read, or that holds no valid orientation. The two
    // `Turned` blocks show that the reader takes the first entry it can read.
    let mut wrong_type = turn.clone();
    wrong_type[12] = 4;
    let mut two_values = turn.clone();
    two_values[14] = 2;
    let mut directory_past_the_end = turn.clone();
    directory_past_the_end[4..8].copy_from_slice(&4000u32.to_le_bytes());
    let mut no_entries = turn.clone();
    no_entries[8] = 0;
    let mut more_entries_than_bytes = turn.clone();
    more_entries_than_bytes[8] = 200;
    // Another tag (0x010F, ASCII) before the orientation.
    let mut second_entry = turn[..10].to_vec();
    second_entry[8] = 2;
    second_entry.extend([0x0F, 0x01, 2, 0, 1, 0, 0, 0, b'a', 0, 0, 0]);
    second_entry.extend(&turn[10..]);
    let blocks: [(&str, Expect, Vec<u8>); 14] = [
        ("no bytes", Stored, Vec::new()),
        ("one byte", Stored, vec![b'I']),
        ("no TIFF header", Stored, b"not a TIFF block".to_vec()),
        ("the TIFF header alone", Stored, turn[..8].to_vec()),
        ("a cut inside the entry", Stored, turn[..15].to_vec()),
        ("an orientation of type LONG", Stored, wrong_type),
        ("an orientation of two values", Stored, two_values),
        ("a directory past the end", Stored, directory_past_the_end),
        ("no directory entry", Stored, no_entries),
        ("more entries than bytes", Turned, more_entries_than_bytes),
        ("orientation 300", Stored, exif(300, false)),
        ("orientation 0x0106", Stored, exif(0x0106, true)),
        ("the orientation in the second entry", Turned, second_entry),
        // The `Exif\0\0` of a JPEG segment before the block. The JPEG case
        // holds it twice, as its reader takes the first one off.
        ("the JPEG prefix inside", Stored, jpeg_exif(&turn)),
    ];
    for (name, expect, block) in &blocks {
        let name = format!("exif with {name}");
        cases.jpeg(&name, *expect, &[(APP1, &jpeg_exif(block))]);
        cases.png(&name, *expect, &[(b"eXIf", block)], &[]);
        cases.webp(&name, *expect, FLAGGED, &[], &[(b"EXIF", block)]);
    }
    for (name, expect, kind, value) in [
        ("LONG", Turned, 4u16, 6u32),
        ("SHORT 0", Stored, 3, 0),
        ("SHORT 9", Stored, 3, 9),
        ("SHORT 300", Stored, 3, 300),
        ("SHORT 0x0106", Stored, 3, 0x0106),
    ] {
        for (order, big_endian) in [("II", false), ("MM", true)] {
            let tiff = base.tiff(Some((kind, value)), big_endian);
            cases.add(format!("tiff, orientation as {name} {order}"), expect, tiff);
        }
    }

    // JPEG: the last EXIF segment before the scan that is not empty.
    let (six, three): (Segment, Segment) = ((APP1, &turn_app1), (APP1, &flip_app1));
    let (xmp, empty): (Segment, Segment) = ((APP1, &xmp_app1), (APP1, b"Exif\0\0"));
    let no_orientation = {
        // The one entry is another tag (0x010F).
        let mut block = turn.clone();
        block[10] = 0x0F;
        block
    };
    let (one_app1, plain_app1) = (jpeg_exif(&exif(1, false)), jpeg_exif(&no_orientation));
    let (one, plain): (Segment, Segment) = ((APP1, &one_app1), (APP1, &plain_app1));
    let no_tiff: Segment = (APP1, b"Exif\0\0this is no TIFF block");
    let app13: Segment = (0xED, b"Photoshop 3.0\x008BIM");
    let app14: Segment = (0xEE, b"Adobe\0\x64\0\0\0\0\x01");
    let jpeg: [(&str, Expect, &[Segment]); 18] = [
        ("two exif segments, 6 then 3", Stored, &[six, three]),
        ("two exif segments, 3 then 6", Turned, &[three, six]),
        ("three exif segments, 1, 6, 3", Stored, &[one, six, three]),
        (
            "an exif segment with no TIFF block, then 6",
            Turned,
            &[no_tiff, six],
        ),
        (
            "6, then an exif segment with no TIFF block",
            Stored,
            &[six, no_tiff],
        ),
        (
            "exif without an orientation, then xmp",
            Stored,
            &[plain, xmp],
        ),
        ("an empty exif segment, then 6", Turned, &[empty, six]),
        ("6, then an empty exif segment", Turned, &[six, empty]),
        ("xmp alone", Stored, &[xmp]),
        ("xmp, then exif", Turned, &[xmp, six]),
        ("exif, then xmp", Turned, &[six, xmp]),
        ("exif in APP2", Stored, &[(0xE2, &turn_app1)]),
        ("exif in a comment", Stored, &[(0xFE, &turn_app1)]),
        ("exif without its prefix", Stored, &[(APP1, &turn)]),
        ("APP1 of four bytes", Stored, &[(APP1, b"Exif")]),
        ("APP1 of no bytes", Stored, &[(APP1, b"")]),
        ("exif after APP13", Turned, &[app13, six]),
        ("exif after APP14", Turned, &[app14, six]),
    ];
    for (name, expect, segments) in jpeg {
        cases.jpeg(name, expect, segments);
    }
    let exif_segment = jpeg_segment(APP1, &turn_app1);
    // The frame header of three components is 2 + 17 bytes, the scan header 2 + 12.
    let frame_end = jpeg_marker(&base.jpeg, 0xC0) + 19;
    let scan_end = jpeg_marker(&base.jpeg, 0xDA) + 14;
    cases.add(
        "jpeg, exif between the frame header and the scan",
        Turned,
        base.jpeg_with_bytes_at(frame_end, &exif_segment),
    );
    cases.add(
        "jpeg, exif after the scan header",
        Stored,
        base.jpeg_with_bytes_at(scan_end, &exif_segment),
    );
    cases.add(
        "jpeg, fill bytes before the exif marker",
        Turned,
        base.jpeg_with_bytes_at(2, &[&[0xFF; 4], exif_segment.as_slice()].concat()),
    );
    // The in-house reader gave no size to a JPEG whose header the `image`
    // crate's decoder refuses.
    for (kind, file) in jpeg_kinds() {
        for tag in [1u16, 3, 6, 8] {
            let app1 = jpeg_segment(APP1, &jpeg_exif(&exif(tag, false)));
            let bytes = [&file[..2], app1.as_slice(), &file[2..]].concat();
            cases.add(format!("jpeg, {kind}, orientation {tag}"), NoSize, bytes);
        }
    }

    // PNG: the first `eXIf` chunk before the pixel data, and nothing else.
    let raw = png_raw_profile(&turn);
    let text = png_text(RAW_PROFILE, &raw);
    let compressed = png_compressed_text(RAW_PROFILE, &raw);
    let app1_text = png_text("Raw profile type APP1", &raw);
    let xmp_text = png_xmp();
    let xmp_compressed = png_compressed_text("XML:com.adobe.xmp", XMP);
    let text_3 = png_text(RAW_PROFILE, &png_raw_profile(&flip));
    let text_prefixed = png_text(RAW_PROFILE, &png_raw_profile(&jpeg_exif(&turn)));
    let international = [RAW_PROFILE.as_bytes(), b"\0\0\0\0\0", raw.as_bytes()].concat();
    let (six, three): (Chunk, Chunk) = ((b"eXIf", &turn), (b"eXIf", &flip));
    let (plain, packed): (Chunk, Chunk) = ((b"tEXt", &text), (b"zTXt", &compressed));
    let (plain_3, prefixed): (Chunk, Chunk) = ((b"tEXt", &text_3), (b"tEXt", &text_prefixed));
    let (xmp, packed_xmp): (Chunk, Chunk) = ((b"iTXt", &xmp_text), (b"zTXt", &xmp_compressed));
    let png: [(&str, Expect, &[Chunk], &[Chunk]); 24] = [
        (
            "two eXIf chunks after the pixels, 3 then 6",
            Stored,
            &[],
            &[three, six],
        ),
        (
            "two eXIf chunks after the pixels, 6 then 3",
            Stored,
            &[],
            &[six, three],
        ),
        ("two raw profiles, 6 then 3", Stored, &[plain, plain_3], &[]),
        ("two raw profiles, 3 then 6", Stored, &[plain_3, plain], &[]),
        ("eXIf 3, then raw profile 6", Stored, &[three, plain], &[]),
        (
            "raw profile 6 before the pixels, eXIf 3 after",
            Stored,
            &[plain],
            &[three],
        ),
        ("raw profile with the JPEG prefix", Stored, &[prefixed], &[]),
        (
            "raw profile in iTXt",
            Stored,
            &[(b"iTXt", &international)],
            &[],
        ),
        (
            "eXIf without an orientation, then xmp iTXt",
            Stored,
            &[(b"eXIf", &no_orientation), xmp],
            &[],
        ),
        ("eXIf after the pixels", Stored, &[], &[six]),
        (
            "eXIf 3 before the pixels, 6 after",
            Stored,
            &[three],
            &[six],
        ),
        (
            "eXIf 6 before the pixels, 3 after",
            Turned,
            &[six],
            &[three],
        ),
        ("two eXIf chunks, 3 then 6", Stored, &[three, six], &[]),
        ("two eXIf chunks, 6 then 3", Turned, &[six, three], &[]),
        ("raw profile tEXt before the pixels", Stored, &[plain], &[]),
        ("raw profile tEXt after the pixels", Stored, &[], &[plain]),
        ("raw profile zTXt before the pixels", Stored, &[packed], &[]),
        ("raw profile zTXt after the pixels", Stored, &[], &[packed]),
        ("raw profile tEXt and zTXt", Stored, &[plain, packed], &[]),
        (
            "raw profile of type APP1",
            Stored,
            &[(b"tEXt", &app1_text)],
            &[],
        ),
        ("raw profile, then eXIf 3", Stored, &[plain, three], &[]),
        ("xmp iTXt", Stored, &[xmp], &[]),
        ("xmp iTXt, then eXIf", Turned, &[xmp, six], &[]),
        ("xmp zTXt", Stored, &[packed_xmp], &[]),
    ];
    for (name, expect, before, after) in png {
        cases.png(name, expect, before, after);
    }
    let mut bad_checksum = base.png_with(&[six], &[]);
    bad_checksum[33 + 8 + turn.len()] ^= 0xFF;
    cases.add("png, eXIf with a bad checksum", Stored, bad_checksum);

    // WebP: the first `EXIF` chunk after the header chunk, flagged or not.
    const XMP_FLAG: u8 = WEBP_XMP_FLAG;
    let odd_block = [turn.as_slice(), &[0]].concat();
    let (six, three): (Chunk, Chunk) = ((b"EXIF", &turn), (b"EXIF", &flip));
    let (xmp, odd_six): (Chunk, Chunk) = ((b"XMP ", XMP.as_bytes()), (b"EXIF", &odd_block));
    let (odd, unknown): (Chunk, Chunk) = ((b"ICCP", b"odd"), (b"abcd", b"unknown chunk"));
    type Webp<'a> = (&'a str, Expect, u8, &'a [Chunk<'a>], &'a [Chunk<'a>]);
    let webp: [Webp; 13] = [
        (
            "exif without an orientation, then xmp",
            Stored,
            XMP_FLAG | FLAGGED,
            &[],
            &[(b"EXIF", &no_orientation), xmp],
        ),
        ("exif not flagged", Turned, 0, &[], &[six]),
        ("exif first, not flagged", Turned, 0, &[six], &[]),
        ("exif flagged and absent", NoSize, FLAGGED, &[], &[]),
        (
            "two exif chunks, 3 then 6",
            Stored,
            FLAGGED,
            &[three],
            &[six],
        ),
        (
            "two exif chunks, 6 then 3",
            Turned,
            FLAGGED,
            &[],
            &[six, three],
        ),
        ("xmp alone", Stored, XMP_FLAG, &[], &[xmp]),
        (
            "xmp, then exif",
            Turned,
            XMP_FLAG | FLAGGED,
            &[],
            &[xmp, six],
        ),
        (
            "exif, then xmp",
            Turned,
            XMP_FLAG | FLAGGED,
            &[],
            &[six, xmp],
        ),
        (
            "a chunk of odd length before exif",
            Turned,
            FLAGGED,
            &[odd],
            &[six],
        ),
        (
            "an unknown chunk before exif",
            Turned,
            FLAGGED,
            &[unknown],
            &[six],
        ),
        (
            "a chunk named exif in lower case",
            Stored,
            0,
            &[],
            &[(b"exif", &turn)],
        ),
        (
            "exif of odd length between two chunks",
            Turned,
            FLAGGED,
            &[odd],
            &[odd_six, unknown],
        ),
    ];
    for (name, expect, flags, before, after) in webp {
        cases.webp(name, expect, flags, before, after);
    }
    // Files that end inside the EXIF chunk, or whose RIFF size ends before it.
    let stored = base.webp_exif_last(&turn);
    let chunk = stored.windows(4).position(|w| w == b"EXIF").unwrap();
    let mut huge = stored[..chunk + 8].to_vec();
    huge[chunk + 4..].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    let mut short_riff = stored.clone();
    short_riff[4..8].copy_from_slice(&(chunk as u32 - 18).to_le_bytes());
    let mut short_riff_not_flagged = short_riff.clone();
    short_riff_not_flagged[20] &= !WEBP_EXIF_FLAG;
    for (name, expect, bytes) in [
        (
            "cut inside the exif chunk",
            Stored,
            &stored[..stored.len() - 1],
        ),
        (
            "cut after the exif chunk header",
            Stored,
            &stored[..chunk + 8],
        ),
        (
            "cut inside the exif chunk header",
            NoSize,
            &stored[..chunk + 6],
        ),
        ("an exif chunk that declares 4 GiB", Stored, &huge[..]),
        ("riff size before the exif chunk", NoSize, &short_riff[..]),
        (
            "riff size before the exif chunk, not flagged",
            Stored,
            &short_riff_not_flagged[..],
        ),
    ] {
        cases.add(format!("webp, {name}"), expect, bytes.to_vec());
    }

    cases.cases
}

/// The cases of `content_cases` whose every prefix is probed: one per format
/// and place of the metadata.
const EVERY_PREFIX: [&str; 26] = [
    "jpeg, no exif",
    "jpeg, orientation 6 II",
    "jpeg, orientation 6 MM",
    "jpeg, three exif segments, 1, 6, 3",
    "jpeg, xmp, then exif",
    "jpeg, exif between the frame header and the scan",
    "png, no exif",
    "png, orientation 6 II",
    "png, eXIf 3, then raw profile 6",
    "png, raw profile, then eXIf 3",
    "png, xmp iTXt, then eXIf",
    "webp, simple format",
    "webp, extended, no exif",
    "webp, orientation 6 II",
    "webp, exif first, orientation 6 MM",
    "webp, exif not flagged",
    "webp, two exif chunks, 3 then 6",
    "webp, xmp, then exif",
    "webp, exif of odd length between two chunks",
    "webp, an exif chunk that declares 4 GiB",
    "tiff, orientation 6 II",
    "tiff, orientation 6 MM",
    "tiff, no orientation",
    "tiff, directory after the pixels",
    "gif",
    "bmp",
];

/// The metadata sizes that the two fetches treat differently: inside the
/// 4 KiB fetch, past it, near the end of the 64 KiB fetch, and past that.
const BLOCK_KIB: [usize; 5] = [2, 8, 40, 60, 100];

/// Files with EXIF blocks, or chunks before them, of `BLOCK_KIB` sizes. The
/// large files, whose pixels alone are longer than the second fetch, take the
/// sizes inside the first fetch and near the end of the second one.
fn paged_cases() -> Vec<Case> {
    use ImageFormat::{Tiff, WebP};
    const FLAGGED: u8 = WEBP_EXIF_FLAG;
    let turn = exif(6, false);
    let turn_chunk: Chunk = (b"EXIF", &turn);
    let mut all = Vec::new();
    for (base, label, sizes) in [
        (&*TINY, "", &BLOCK_KIB[..]),
        (&*LARGE, "large ", &[2, 60][..]),
    ] {
        let mut cases = Cases::new(base, label);
        cases.jpeg("no exif", Stored, &[]);
        cases.png("no exif", Stored, &[], &[]);
        cases.add("webp, simple format", Stored, base.encoded(WebP));
        cases.webp("small exif last", Turned, FLAGGED, &[], &[turn_chunk]);
        cases.webp(
            "small exif last, not flagged",
            Turned,
            0,
            &[],
            &[turn_chunk],
        );
        cases.add("tiff", Turned, base.tiff(Some((3, 6)), false));
        cases.add(
            "tiff, directory after the pixels",
            Stored,
            base.encoded(Tiff),
        );
        if !label.is_empty() {
            // The eXIf chunk is past both fetches.
            cases.png("eXIf after the pixels", Stored, &[], &[(b"eXIf", &turn)]);
        }
        for &kib in sizes {
            let (block, filler) = (padded_exif(kib * 1024), vec![b'x'; kib * 1024]);
            // A JPEG segment holds less than 64 KiB.
            if kib < 64 {
                let name = format!("{kib} KiB exif");
                cases.jpeg(&name, Turned, &[(APP1, &jpeg_exif(&block))]);
                let name = format!("{kib} KiB comment before exif");
                cases.jpeg(&name, Turned, &[(0xFE, &filler), (APP1, &jpeg_exif(&turn))]);
            }
            let name = format!("{kib} KiB eXIf");
            cases.png(&name, Turned, &[(b"eXIf", &block)], &[]);
            let text = png_text("Comment", &"x".repeat(kib * 1024));
            let name = format!("{kib} KiB text before eXIf");
            cases.png(&name, Turned, &[(b"tEXt", &text), (b"eXIf", &turn)], &[]);
            let name = format!("{kib} KiB exif last");
            cases.webp(&name, Turned, FLAGGED, &[], &[(b"EXIF", &block)]);
            let name = format!("{kib} KiB exif first");
            cases.webp(&name, Turned, FLAGGED, &[(b"EXIF", &block)], &[]);
            let name = format!("{kib} KiB chunk before exif");
            cases.webp(
                &name,
                Turned,
                FLAGGED,
                &[(b"ICCP", &filler), turn_chunk],
                &[],
            );
            let name = format!("{kib} KiB chunk between the pixels and exif");
            cases.webp(
                &name,
                Turned,
                FLAGGED,
                &[],
                &[(b"abcd", &filler), turn_chunk],
            );
        }
        all.extend(cases.cases);
    }
    all
}

/// Prefix lengths of a file of `paged_cases`: steps through the first
/// 72 KiB, wider steps after it, and the lengths next to each fetch size, to
/// the start and the end of the EXIF block, and to the end of the file.
fn paged_lengths(bytes: &[u8]) -> Vec<usize> {
    let len = bytes.len();
    let mut lengths: Vec<usize> = (0..len.min(72 * 1024)).step_by(1021).collect();
    lengths.extend((72 * 1024..len).step_by(16381));
    let mut near = |at: usize| lengths.extend(at.saturating_sub(3)..=at + 3);
    near(SMALL_FETCH);
    near(LARGE_FETCH);
    near(len);
    for name in [b"EXIF", b"eXIf", b"Exif"] {
        if let Some(start) = bytes.windows(4).position(|window| window == name) {
            near(start);
            for kib in BLOCK_KIB {
                near(start + kib * 1024);
            }
        }
    }
    lengths.retain(|&length| length <= len);
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// The files of the corpus for which Pillow gives another size than the
/// in-house reader gave, or for which the routing path does: the case, the
/// size that Pillow gives, and the size that the routing path gives. For
/// every other case Pillow gives the size that the case names.
///
/// The Pillow column is the size that Pillow 12.3.0 on libjpeg-turbo 3.1.4.1
/// gives for the whole file after `Image.open`, `load()` and
/// `ImageOps.exif_transpose`, which is what the image loader of the vLLM
/// worker runs: `ImageLoader`, then vLLM's `normalize_image`. Pillow loads
/// every file of the corpus that it opens. `NoSize` there: `Image.open`
/// refuses the file, and the worker fails the request. That loader opens
/// JPEG, PNG and WebP only; the other formats of the corpus are compared
/// with Pillow all the same.
const PILLOW: &[(&str, Expect, Expect)] = &[
    // The routing path follows Pillow where the in-house reader did not:
    // several EXIF segments of a JPEG, the `Exif\0\0` of a JPEG segment before
    // the block of a PNG or WebP, an `eXIf` chunk after the pixel data, the
    // last of several `eXIf` chunks, the legacy text profile of a PNG, an
    // orientation in an XMP packet when the EXIF data holds none, and a JPEG
    // whose header the `image` crate refuses.
    ("png, exif with the JPEG prefix inside", Turned, Turned),
    ("webp, exif with the JPEG prefix inside", Turned, Turned),
    ("jpeg, two exif segments, 6 then 3", Turned, Turned),
    ("jpeg, two exif segments, 3 then 6", Stored, Stored),
    (
        "jpeg, an exif segment with no TIFF block, then 6",
        Stored,
        Stored,
    ),
    (
        "jpeg, 6, then an exif segment with no TIFF block",
        Turned,
        Turned,
    ),
    ("jpeg, arithmetic coding, orientation 1", Stored, Stored),
    ("jpeg, arithmetic coding, orientation 3", Stored, Stored),
    ("jpeg, arithmetic coding, orientation 6", Turned, Turned),
    ("jpeg, arithmetic coding, orientation 8", Turned, Turned),
    (
        "jpeg, progressive arithmetic coding, orientation 1",
        Stored,
        Stored,
    ),
    (
        "jpeg, progressive arithmetic coding, orientation 3",
        Stored,
        Stored,
    ),
    (
        "jpeg, progressive arithmetic coding, orientation 6",
        Turned,
        Turned,
    ),
    (
        "jpeg, progressive arithmetic coding, orientation 8",
        Turned,
        Turned,
    ),
    ("jpeg, lossless, orientation 1", Stored, Stored),
    ("jpeg, lossless, orientation 3", Stored, Stored),
    ("jpeg, lossless, orientation 6", Turned, Turned),
    ("jpeg, lossless, orientation 8", Turned, Turned),
    ("jpeg, 3x1 sampling, orientation 1", Stored, Stored),
    ("jpeg, 3x1 sampling, orientation 3", Stored, Stored),
    ("jpeg, 3x1 sampling, orientation 6", Turned, Turned),
    ("jpeg, 3x1 sampling, orientation 8", Turned, Turned),
    ("jpeg, a DNL segment, orientation 1", Stored, Stored),
    ("jpeg, a DNL segment, orientation 3", Stored, Stored),
    ("jpeg, a DNL segment, orientation 6", Turned, Turned),
    ("jpeg, a DNL segment, orientation 8", Turned, Turned),
    (
        "png, two eXIf chunks after the pixels, 3 then 6",
        Turned,
        Turned,
    ),
    ("png, two raw profiles, 3 then 6", Turned, Turned),
    ("png, raw profile with the JPEG prefix", Turned, Turned),
    ("png, eXIf after the pixels", Turned, Turned),
    ("png, eXIf 3 before the pixels, 6 after", Turned, Turned),
    ("png, eXIf 6 before the pixels, 3 after", Stored, Stored),
    ("png, two eXIf chunks, 3 then 6", Turned, Turned),
    ("png, two eXIf chunks, 6 then 3", Stored, Stored),
    ("png, raw profile tEXt before the pixels", Turned, Turned),
    ("png, raw profile tEXt after the pixels", Turned, Turned),
    ("png, raw profile zTXt before the pixels", Turned, Turned),
    ("png, raw profile zTXt after the pixels", Turned, Turned),
    ("large png, eXIf after the pixels", Turned, Turned),
    (
        "jpeg, exif without an orientation, then xmp",
        Turned,
        Turned,
    ),
    ("jpeg, xmp alone", Turned, Turned),
    (
        "png, eXIf without an orientation, then xmp iTXt",
        Turned,
        Turned,
    ),
    ("png, xmp iTXt", Turned, Turned),
    (
        "webp, exif without an orientation, then xmp",
        Turned,
        Turned,
    ),
    ("webp, xmp alone", Turned, Turned),
    // Pillow refuses the file, and the routing path has another size than
    // the in-house reader had: a PNG chunk with a bad checksum, which the
    // crate reads, and JPEG samples of 12 bits.
    ("jpeg, 12-bit samples, orientation 1", NoSize, Stored),
    ("jpeg, 12-bit samples, orientation 3", NoSize, Stored),
    ("jpeg, 12-bit samples, orientation 6", NoSize, Turned),
    ("jpeg, 12-bit samples, orientation 8", NoSize, Turned),
    ("png, eXIf with a bad checksum", NoSize, Turned),
    // Pillow inflates a compressed XMP text chunk and takes the orientation
    // from it. `dynamo-multimodal` does not inflate the chunk and refuses the
    // read, so the image has no routing size. The in-house reader gave the
    // stored size.
    ("png, xmp zTXt", Turned, NoSize),
    // The routing path gives what the in-house reader gave, which is not
    // Pillow's size. Pillow reads an orientation of type LONG or of two
    // values, a second `Exif\0\0` in a JPEG segment, a legacy profile in an
    // `iTXt` chunk, and the later of a `tEXt` and a `zTXt` profile. It does
    // not read a WebP `EXIF` chunk that the header does not flag, and it
    // opens a WebP whose header flags a chunk that is absent. It refuses a
    // WebP file that ends inside a chunk or after its RIFF size, and the PAM
    // file that the `image` crate writes as PNM.
    ("pnm", NoSize, Stored),
    (
        "jpeg, exif with an orientation of type LONG",
        Turned,
        Stored,
    ),
    ("png, exif with an orientation of type LONG", Turned, Stored),
    (
        "webp, exif with an orientation of type LONG",
        Turned,
        Stored,
    ),
    (
        "jpeg, exif with an orientation of two values",
        Turned,
        Stored,
    ),
    (
        "png, exif with an orientation of two values",
        Turned,
        Stored,
    ),
    (
        "webp, exif with an orientation of two values",
        Turned,
        Stored,
    ),
    ("jpeg, exif with the JPEG prefix inside", Turned, Stored),
    ("png, raw profile in iTXt", Turned, Stored),
    ("png, raw profile tEXt and zTXt", Turned, Stored),
    ("webp, exif not flagged", Stored, Turned),
    ("webp, exif first, not flagged", Stored, Turned),
    ("webp, exif flagged and absent", Stored, NoSize),
    ("webp, cut inside the exif chunk", NoSize, Stored),
    ("webp, cut after the exif chunk header", NoSize, Stored),
    ("webp, an exif chunk that declares 4 GiB", NoSize, Stored),
    (
        "webp, riff size before the exif chunk, not flagged",
        NoSize,
        Stored,
    ),
    ("webp, small exif last, not flagged", Stored, Turned),
    ("large webp, small exif last, not flagged", Stored, Turned),
];

/// The outcome of one read of `bytes`, which is the same for the routing path
/// and for the in-house reader.
fn same_outcome(name: &str, bytes: &[u8], last_attempt: bool) -> Outcome {
    let ours = outcome(in_house(bytes, last_attempt), last_attempt);
    let theirs = outcome(with_the_crate(bytes, last_attempt), last_attempt);
    let len = bytes.len();
    assert_eq!(
        ours, theirs,
        "{name}: {len} bytes, last_attempt={last_attempt}"
    );
    ours
}

/// The case for which the routing path gives another size than the in-house
/// reader gave.
fn routed_otherwise(case: &Case) -> bool {
    PILLOW
        .iter()
        .any(|row| row.0 == case.name && row.2 != case.expect)
}

/// The JPEG whose header the `image` crate's decoder (zune-jpeg) refuses.
fn image_crate_refuses_jpeg(bytes: &[u8]) -> bool {
    matches!(image::guess_format(bytes), Ok(ImageFormat::Jpeg))
        && image::ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg)
            .into_decoder()
            .is_err()
}

/// Complete files, inline and over HTTP. The in-house reader gives the size
/// that the case names. The routing path gives the same size with the same
/// number of fetches, but for the files of `PILLOW`, where it gives the size
/// that the table names. The crate call under `ExifSources::VllmRs` does what
/// the in-house reader did, but for the JPEG headers that the `image` crate
/// refuses, where it does what the routing path does.
#[test]
fn complete_files_give_the_expected_size() {
    let mut cases = content_cases();
    cases.extend(paged_cases());
    let (mut rows, mut refused) = (0, 0);
    for case in &cases {
        let Case { name, bytes, .. } = case;
        case.assert_outcome(&inline(in_house, bytes), case.expect);
        let row = PILLOW.iter().find(|row| row.0 == name);
        match row {
            Some(row) => {
                rows += 1;
                case.assert_outcome(&inline(with_the_crate, bytes), row.2);
            }
            None => {
                case.assert_outcome(&same_outcome(name, bytes, true), case.expect);
                // The first read, of a file that fits the first fetch.
                same_outcome(name, bytes, false);
                assert_eq!(
                    fetched(in_house, bytes),
                    fetched(with_the_crate, bytes),
                    "{name}"
                );
            }
        }
        let like_vllm_rs: Read = if image_crate_refuses_jpeg(bytes) && dimensions(bytes).is_ok() {
            refused += 1;
            with_the_crate
        } else {
            in_house
        };
        assert_eq!(
            inline(as_vllm_rs, bytes),
            inline(like_vllm_rs, bytes),
            "{name}"
        );
        assert_eq!(
            fetched(as_vllm_rs, bytes),
            fetched(like_vllm_rs, bytes),
            "{name}"
        );
    }
    // Each row of the table names a case, and the names are not used twice.
    assert_eq!(rows, PILLOW.len());
    assert_eq!(refused, 24);
    let turned = cases.iter().filter(|case| case.expect == Turned).count();
    assert!(
        cases.len() > 300 && turned > 100,
        "{} {turned}",
        cases.len()
    );
}

/// Every prefix of the small files: the same size, the same refetch, or the
/// same failure with the same text.
#[test]
fn prefixes_of_small_files_give_the_same_outcome() {
    let cases = content_cases();
    for name in EVERY_PREFIX {
        let case = cases.iter().find(|case| case.name == name).expect(name);
        assert!(!routed_otherwise(case), "{name}");
        assert!(case.bytes.len() < SMALL_FETCH, "{name}");
        for len in 0..=case.bytes.len() {
            for last_attempt in [false, true] {
                same_outcome(name, &case.bytes[..len], last_attempt);
            }
        }
    }
}

/// Prefixes of files whose metadata reaches past a fetch size.
#[test]
fn prefixes_of_paged_files_give_the_same_outcome() {
    for case in &paged_cases() {
        if routed_otherwise(case) {
            continue;
        }
        let Case { name, bytes, .. } = case;
        for len in paged_lengths(bytes) {
            for last_attempt in [false, true] {
                same_outcome(name, &bytes[..len], last_attempt);
            }
        }
    }
}

/// What the ranged fetches end with, for the files where the fetch size
/// matters. Two fetches: the first 4 KiB were not enough.
#[test]
fn the_fetches_end_the_same_way() {
    let cases = paged_cases();
    for (name, fetches, expect) in [
        // JPEG and PNG have no size before the scan or the pixel data, so a
        // block that the first fetch cuts costs one more fetch.
        ("jpeg, 2 KiB exif", 1, Turned),
        ("jpeg, 8 KiB exif", 2, Turned),
        ("large jpeg, 60 KiB exif", 2, Turned),
        ("png, 2 KiB eXIf", 1, Turned),
        ("large png, 60 KiB eXIf", 2, Turned),
        ("png, 100 KiB eXIf", 2, NoSize),
        // WebP has its size before the EXIF chunk. A chunk that the first
        // fetch cuts costs one more fetch. A chunk that the second fetch
        // cuts too gives the stored size.
        ("webp, 2 KiB exif last", 1, Turned),
        ("webp, 8 KiB exif last", 2, Turned),
        ("webp, 60 KiB exif last", 2, Turned),
        ("webp, 100 KiB exif last", 2, Stored),
        // The header flags an EXIF chunk, and the chunk starts past the
        // fetch: image-webp refuses the header. That costs one more fetch,
        // and the size when the second fetch does not reach the chunk.
        ("webp, 8 KiB chunk between the pixels and exif", 2, Turned),
        ("webp, 100 KiB chunk between the pixels and exif", 2, NoSize),
        ("large webp, small exif last", 2, NoSize),
        // Not flagged, and past the fetch: the stored size, and no refetch.
        ("large webp, small exif last, not flagged", 1, Stored),
        // A TIFF directory at the end of the file is past both fetches.
        ("large tiff", 1, Turned),
        ("large tiff, directory after the pixels", 2, NoSize),
        // A PNG `eXIf` chunk after the pixel data is past both fetches too.
        // Pillow reads it, so the size that routing has here is not Pillow's.
        ("large png, eXIf after the pixels", 1, Stored),
    ] {
        let case = cases.iter().find(|case| case.name == name).expect(name);
        for read in [in_house as Read, with_the_crate] {
            let (count, end) = fetched(read, &case.bytes);
            assert_eq!(count, fetches, "{name}");
            case.assert_outcome(&end, expect);
        }
    }
}

/// The fetches of the files of `PILLOW` that end another way than before.
#[test]
fn the_fetches_of_a_file_that_pillow_reads_otherwise() {
    let cases = content_cases();
    for (name, before, now) in [
        // An `eXIf` chunk after the pixel data of a file that fits the fetch.
        ("png, eXIf after the pixels", (1, Stored), (1, Turned)),
        // Two legacy profiles are EXIF that cannot be read: one more fetch.
        ("png, raw profile tEXt and zTXt", (1, Stored), (2, Stored)),
        // An XMP packet gives the orientation when the EXIF data holds none.
        ("jpeg, xmp alone", (1, Stored), (1, Turned)),
        ("png, xmp iTXt", (1, Stored), (1, Turned)),
        ("webp, xmp alone", (1, Stored), (1, Turned)),
        // A compressed XMP packet is not read: one more fetch, and no size.
        ("png, xmp zTXt", (1, Stored), (2, NoSize)),
        // No second fetch for a header that only the `image` crate refuses.
        (
            "jpeg, arithmetic coding, orientation 6",
            (2, NoSize),
            (1, Turned),
        ),
    ] {
        let case = cases.iter().find(|case| case.name == name).expect(name);
        for (read, (fetches, expect)) in [(in_house as Read, before), (with_the_crate as Read, now)]
        {
            let (count, end) = fetched(read, &case.bytes);
            assert_eq!(count, fetches, "{name}");
            case.assert_outcome(&end, expect);
        }
    }
}

/// The values that a byte of a seed file takes.
fn some_values(byte: u8) -> Vec<u8> {
    vec![
        0x00,
        0xFF,
        byte ^ 0x01,
        byte ^ 0x80,
        byte.wrapping_add(1),
        // JPEG: an arithmetic-coded frame, a DNL marker, a sampling factor of 3.
        0xC9,
        0xDC,
        0x31,
    ]
}

fn all_values(_: u8) -> Vec<u8> {
    (0..=255).collect()
}

/// How the two reads differ over the changed files of one seed.
#[derive(Debug, Default)]
struct Differences {
    /// A JPEG with a stored size whose header the `image` crate refuses: no
    /// size before, a size now.
    refused: usize,
    /// An orientation that the in-house reader could not read, in a file
    /// that is complete: it asked for the second fetch and then used the
    /// stored size. The crate call uses the stored size at once.
    no_refetch: usize,
    /// Any other difference.
    unexpected: Vec<String>,
}

/// Sets each byte of the header of each seed file to each of `values`, and
/// compares the two reads of the changed file, before the last attempt and
/// on it.
fn changed_bytes(values: fn(u8) -> Vec<u8>) -> Vec<(&'static str, Differences)> {
    let base = &*TINY;
    let turn = exif(6, false);
    let jpeg = base.jpeg_with(&[(APP1, &jpeg_exif(&turn))]);
    let jpeg_header = jpeg_marker(&jpeg, 0xDA) + 14;
    let tiff_header = 8 + 2 + 12 * 10 + 4;
    let webp_last = base.webp_exif_last(&turn);
    let webp_first = base.webp_exif_first(&turn);
    let png = base.png_with(&[(b"eXIf", &turn)], &[]);
    let seeds: [(&str, Vec<u8>, usize, bool); 6] = [
        ("jpeg", jpeg, jpeg_header, false),
        ("webp, exif last", webp_last, usize::MAX, false),
        ("webp, exif first", webp_first, usize::MAX, false),
        (
            "tiff II",
            base.tiff(Some((3, 6)), false),
            tiff_header,
            false,
        ),
        ("tiff MM", base.tiff(Some((3, 6)), true), tiff_header, false),
        // The header chunk and the eXIf chunk, with their checksums set right.
        ("png", png, 33 + 12 + turn.len(), true),
    ];
    let mut differences = Vec::new();
    for (name, seed, header, checksums) in seeds {
        assert_eq!(inline(in_house, &seed), size(base.turned()), "{name}");
        let mut count = Differences::default();
        for position in 0..seed.len().min(header) {
            for value in values(seed[position]) {
                if value == seed[position] {
                    continue;
                }
                let mut bytes = seed.clone();
                bytes[position] = value;
                if checksums {
                    bytes = png_with_checksums(bytes);
                }
                let reads = |read: Read| {
                    (
                        outcome(read(&bytes, false), false),
                        outcome(read(&bytes, true), true),
                    )
                };
                let (before, now) = (reads(in_house), reads(with_the_crate));
                let sized = |outcome: &Outcome| matches!(outcome, Outcome::Size(..));
                if before == now {
                    continue;
                }
                if image_crate_refuses_jpeg(&bytes)
                    && dimensions(&bytes).is_ok()
                    && !sized(&before.0)
                    && !sized(&before.1)
                    && sized(&now.0)
                    && sized(&now.1)
                {
                    count.refused += 1;
                } else if before.0 == Outcome::FetchMore && now.0 == now.1 && before.1 == now.1 {
                    count.no_refetch += 1;
                } else if count.unexpected.len() < 20 {
                    count.unexpected.push(format!(
                        "byte {position} set to {value:#04x}: {before:?} and {now:?}"
                    ));
                }
            }
        }
        differences.push((name, count));
    }
    differences
}

/// Headers with one byte changed give the same outcome, but for the two
/// kinds of `Differences`: a JPEG header that the `image` crate refuses, and
/// a TIFF Orientation tag that its decoder cannot read.
fn assert_the_named_differences(differences: Vec<(&'static str, Differences)>) {
    for (name, count) in differences {
        println!(
            "{name}: {} refused, {} without a refetch",
            count.refused, count.no_refetch
        );
        assert!(
            count.unexpected.is_empty(),
            "{name}: {:#?}",
            count.unexpected
        );
        assert_eq!(count.refused > 0, name == "jpeg", "{name}: {count:?}");
        assert_eq!(
            count.no_refetch > 0,
            name.starts_with("tiff"),
            "{name}: {count:?}"
        );
    }
}

#[test]
fn changed_header_bytes_give_the_same_outcome() {
    assert_the_named_differences(changed_bytes(some_values));
}

/// The same with every value of every byte: about 550,000 files.
#[test]
#[ignore = "takes about a minute"]
fn every_changed_header_byte_gives_the_same_outcome() {
    assert_the_named_differences(changed_bytes(all_values));
}
