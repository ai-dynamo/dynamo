// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Once;

use anyhow::Result;
use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::{
    DecodeOptions, DecodedImage, ExifOptions, ExifSources, PixelFormat, SourceFormat,
    decode_channels,
};
use dynamo_runtime::error::{DynamoError, ErrorType};
use image::{ColorType, ImageFormat};
use ndarray::Array3;
use serde::{Deserialize, Serialize};

use super::super::common::EncodedMediaData;
use super::super::rdma::DecodedMediaData;
use super::{DecodedMediaMetadata, Decoder};
use dynamo_model_card::media_config::{ExifSources as CardExifSources, ImageDecoder};

/// Chose the JPEG decoder while the frontend had two: the system's libturbojpeg (the
/// default) or the `image` crate (`0`). Every JPEG now decodes with the libjpeg-turbo that
/// `dynamo-multimodal` links, so the variable is accepted and selects nothing.
const ENABLE_LIBJPEG_ENV: &str = "DYN_MM_ENABLE_LIBJPEG";
static ENABLE_LIBJPEG_WARNING: Once = Once::new();

#[allow(clippy::upper_case_acronyms)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub(crate) enum ImageLayout {
    HWC,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub(crate) struct ImageMetadata {
    pub(crate) format: Option<ImageFormat>,
    pub(crate) color_type: ColorType,
    pub(crate) layout: ImageLayout,
}

impl Decoder for ImageDecoder {
    fn with_runtime(&self, runtime: Option<&Self>) -> Self {
        match runtime {
            Some(r) => {
                let mut d = r.clone();
                d.limits.clone_from(&self.limits);
                d.apply_exif_orientation = self.apply_exif_orientation;
                d.exif_sources = self.exif_sources;
                d
            }
            None => self.clone(),
        }
    }

    /// Decodes with `dynamo-multimodal` to the image that Pillow's `Image.open` loads, which is
    /// where the image loader of a worker's engine starts: 8-bit samples, rows from the top
    /// (HWC), as gray, gray with alpha, RGB or RGBA. The channels follow the mode that Pillow
    /// opens the file in, which is not always what the file stores: a palette is RGB, and a
    /// transparent color is an alpha channel. `decode_channels` has the rule of each mode.
    /// The error of a host fault is a [`DynamoError`] of type `Internal`. Every other error
    /// is about the input and carries no class, so that the media loader answers it as a bad
    /// request.
    fn decode(&self, data: EncodedMediaData) -> Result<DecodedMediaData> {
        let bytes = data.into_bytes()?;
        let image = decode_channels(&bytes, &decode_options(self)).map_err(decode_error)?;
        decoded_image_to_media_data(image)
    }
}

/// The settings of `decoder` as `dynamo-multimodal` takes them.
fn decode_options(decoder: &ImageDecoder) -> DecodeOptions {
    let limits = &decoder.limits;
    let mut options = DecodeOptions::default();
    // With an EXIF turn, the size limits apply to the turned image.
    options.limits.max_width = limits.max_image_width.map(|width| width as usize);
    options.limits.max_height = limits.max_image_height.map(|height| height as usize);
    // `max_alloc` bounds both the buffer that goes to the worker and the pixel memory of the
    // decode. The crate counts three RGBA canvases for an animated WebP and four bytes per
    // pixel for a CMYK JPEG.
    options.max_output_bytes = limits.max_alloc;
    options.decode_budget = limits.max_alloc;
    // TIFF, ICO, PNM and QOI as well as JPEG, PNG, WebP, GIF and BMP: the formats that Pillow
    // opens and the crate decodes. The `image-extra-formats` feature of the crate builds
    // their decoders. The crate refuses every other format.
    options.other_formats = true;
    // `options.jpeg_scan_limit` keeps its default, the 500 scans of libjpeg-turbo.
    if decoder.apply_exif_orientation {
        let mut exif = ExifOptions::default();
        // The EXIF data that the worker's image loader reads, as its model card names it.
        exif.sources = match decoder.exif_sources {
            CardExifSources::VllmRs => ExifSources::VllmRs,
            CardExifSources::Pillow => ExifSources::Pillow,
        };
        // EXIF that cannot be read turns nothing. Both loaders ignore such EXIF: vLLM
        // suppresses an exception of Pillow's `exif_transpose`, and vllm-rs takes an
        // orientation that it cannot read as none.
        exif.ignore_unreadable = true;
        options.exif = Some(exif);
    }
    options
}

/// `Internal` means a fault of the frontend, such as a pixel buffer within the limits that the
/// host could not allocate, so it stays a 500. The other kinds blame the input and stay
/// unclassified: the media loader turns them into a 400 with its fixed public message.
fn decode_error(error: MmError) -> anyhow::Error {
    if !matches!(error, MmError::Internal { .. }) {
        return error.into();
    }
    let error = anyhow::Error::new(error);
    DynamoError::builder()
        .error_type(ErrorType::Internal)
        .message(format!("Image decode failed in the frontend: {error:#}"))
        .build()
        .into()
}

fn decoded_image_to_media_data(image: DecodedImage) -> Result<DecodedMediaData> {
    let shape = (image.height, image.width, image.pixel_format.channels());
    let metadata = ImageMetadata {
        format: image_format(image.source_format),
        color_type: color_type(image.pixel_format),
        layout: ImageLayout::HWC,
    };
    let array = Array3::from_shape_vec(shape, image.pixels)?;
    let mut decoded: DecodedMediaData = array.try_into()?;
    decoded.tensor_info.metadata = Some(DecodedMediaMetadata::Image(metadata));
    Ok(decoded)
}

/// The `image` crate's name of the container, which the descriptor carries to the worker.
fn image_format(source: SourceFormat) -> Option<ImageFormat> {
    Some(match source {
        SourceFormat::Jpeg => ImageFormat::Jpeg,
        SourceFormat::Png => ImageFormat::Png,
        SourceFormat::WebP => ImageFormat::WebP,
        SourceFormat::Gif => ImageFormat::Gif,
        SourceFormat::Bmp => ImageFormat::Bmp,
        SourceFormat::Tiff => ImageFormat::Tiff,
        SourceFormat::Ico => ImageFormat::Ico,
        SourceFormat::Pnm => ImageFormat::Pnm,
        SourceFormat::Qoi => ImageFormat::Qoi,
        // `SourceFormat` is non-exhaustive. A format that a later crate release adds has no
        // name here until this match gets it; the pixels still go to the worker.
        _ => return None,
    })
}

/// The `image` crate's name of the channels, which the descriptor carries to the worker.
fn color_type(pixel_format: PixelFormat) -> ColorType {
    match pixel_format {
        PixelFormat::L8 => ColorType::L8,
        PixelFormat::La8 => ColorType::La8,
        PixelFormat::Rgb8 => ColorType::Rgb8,
        PixelFormat::Rgba8 => ColorType::Rgba8,
    }
}

/// Logs one warning for the life of the process when `DYN_MM_ENABLE_LIBJPEG` is set, to any
/// value: the variable no longer selects a JPEG decoder.
pub(crate) fn warn_if_libjpeg_setting_is_ignored() {
    if std::env::var_os(ENABLE_LIBJPEG_ENV).is_some() {
        ENABLE_LIBJPEG_WARNING.call_once(|| {
            tracing::warn!(
                "{ENABLE_LIBJPEG_ENV} is set but has no effect: the frontend decodes every \
                 JPEG with its built-in libjpeg-turbo. Remove the variable."
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::rdma::DataType;
    use super::*;
    use dynamo_model_card::media_config::{
        DEFAULT_IMAGE_MAX_ALLOC as DEFAULT_MAX_ALLOC, ImageDecoderLimits,
    };
    use image::{DynamicImage, ImageBuffer};
    use rstest::rstest;
    use std::io::Cursor;

    /// A file of `lib/frontend/llm/tests/data/media`, which holds its bytes as base64.
    macro_rules! media_fixture {
        ($name:literal) => {{
            use base64::{Engine as _, engine::general_purpose};
            const B64: &str = include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../llm/tests/data/media/",
                $name
            ));
            general_purpose::STANDARD.decode(B64.trim()).unwrap()
        }};
    }

    fn create_encoded_media_data(bytes: Vec<u8>) -> EncodedMediaData {
        EncodedMediaData {
            bytes,
            b64_encoded: false,
        }
    }

    fn create_test_image(
        width: u32,
        height: u32,
        channels: u32,
        format: image::ImageFormat,
    ) -> Vec<u8> {
        // Create dynamic image based on number of channels with constant values
        let pixels = vec![128u8; channels as usize].repeat((width * height) as usize);
        let dynamic_image = match channels {
            1 => DynamicImage::ImageLuma8(
                ImageBuffer::from_vec(width, height, pixels).expect("Failed to create image"),
            ),
            3 => DynamicImage::ImageRgb8(
                ImageBuffer::from_vec(width, height, pixels).expect("Failed to create image"),
            ),
            4 => DynamicImage::ImageRgba8(
                ImageBuffer::from_vec(width, height, pixels).expect("Failed to create image"),
            ),
            _ => unreachable!("Already validated channel count above"),
        };

        // Encode to bytes
        let mut bytes = Vec::new();
        dynamic_image
            .write_to(&mut Cursor::new(&mut bytes), format)
            .expect("Failed to encode test image");
        bytes
    }

    /// EXIF with orientation 6 (rotate 90 degrees clockwise), as a camera stores a portrait photo.
    const EXIF_ROTATE_90: &[u8] =
        b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";

    fn encode_with_exif<E: image::ImageEncoder>(mut encoder: E, image: &image::RgbImage) {
        encoder.set_exif_metadata(EXIF_ROTATE_90.to_vec()).unwrap();
        encoder
            .write_image(
                image.as_raw(),
                image.width(),
                image.height(),
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
    }

    #[rstest]
    fn test_exif_orientation_is_applied_only_when_enabled(
        #[values(ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP)] format: ImageFormat,
        #[values(false, true)] apply_exif_orientation: bool,
    ) {
        use dynamo_memory::actions::Slice as _;

        let mut source = image::RgbImage::new(3, 2);
        source.put_pixel(0, 0, image::Rgb([255, 0, 0]));
        let mut bytes = Vec::new();
        match format {
            ImageFormat::Png => {
                encode_with_exif(image::codecs::png::PngEncoder::new(&mut bytes), &source)
            }
            ImageFormat::WebP => encode_with_exif(
                image::codecs::webp::WebPEncoder::new_lossless(&mut bytes),
                &source,
            ),
            _ => encode_with_exif(image::codecs::jpeg::JpegEncoder::new(&mut bytes), &source),
        }

        let decoded = ImageDecoder {
            apply_exif_orientation,
            ..Default::default()
        }
        .decode(create_encoded_media_data(bytes))
        .unwrap();
        // Upright: 2 wide, 3 tall, and the red pixel moved to the top right.
        // Stored: 3 wide, 2 tall, and the red pixel stays at the top left.
        let (shape, first_pixels) = if apply_exif_orientation {
            (vec![3, 2, 3], [0, 0, 0, 255, 0, 0])
        } else {
            (vec![2, 3, 3], [255, 0, 0, 0, 0, 0])
        };
        assert_eq!(decoded.tensor_info.shape, shape);
        if format != ImageFormat::Jpeg {
            // SAFETY: nothing else holds the storage.
            let pixels = unsafe { decoded.data.as_slice() }.unwrap();
            assert_eq!(&pixels[..6], &first_pixels);
        }
    }

    #[test]
    fn test_exif_rotation_is_checked_against_limits() {
        let mut bytes = Vec::new();
        let source = image::RgbImage::new(3, 2);
        encode_with_exif(image::codecs::png::PngEncoder::new(&mut bytes), &source);
        let decoder = ImageDecoder {
            limits: ImageDecoderLimits {
                max_image_height: Some(2),
                ..Default::default()
            },
            apply_exif_orientation: true,
            ..Default::default()
        };
        let error = decoder
            .decode(create_encoded_media_data(bytes))
            .unwrap_err();
        // The error names the turned size: 2 wide, 3 tall.
        assert!(is_limit_exceeded(&error), "{error:#}");
        assert!(error.to_string().contains("2x3"), "{error:#}");
    }

    /// The size limits apply to the turned image only. The decoder that this crate had before
    /// checked the stored size as well, so this image failed a width limit of 2.
    #[test]
    fn test_size_limits_apply_to_the_turned_image() {
        let mut bytes = Vec::new();
        let source = image::RgbImage::new(3, 2);
        encode_with_exif(image::codecs::png::PngEncoder::new(&mut bytes), &source);
        let decoder = |max_image_width, apply_exif_orientation| ImageDecoder {
            limits: ImageDecoderLimits {
                max_image_width: Some(max_image_width),
                ..Default::default()
            },
            apply_exif_orientation,
            ..Default::default()
        };
        // Stored 3 wide and 2 tall; turned 2 wide and 3 tall.
        let turned = decoder(2, true)
            .decode(create_encoded_media_data(bytes.clone()))
            .unwrap();
        assert_eq!(turned.tensor_info.shape, vec![3, 2, 3]);
        // Without the turn, the stored width counts.
        let error = decoder(2, false)
            .decode(create_encoded_media_data(bytes))
            .unwrap_err();
        assert!(is_limit_exceeded(&error), "{error:#}");
    }

    /// A TIFF turns by its Orientation tag with or without `apply_exif_orientation`, because
    /// Pillow's TIFF reader turns the image as it loads it: Pillow 12.3.0 `Image.open(tiff)`
    /// is 1 wide and 2 tall after `load()`. The decoder that this crate had before turned a
    /// TIFF only with the option.
    #[test]
    fn test_tiff_orientation_tag_turns_the_image() {
        use dynamo_memory::actions::Slice as _;

        // A 2x1 grey TIFF with the pixels 10 and 20 and Orientation 6 (rotate 90 degrees
        // clockwise). Each entry is a tag, a type (3 is SHORT, 4 is LONG), a count of one and
        // a value: the size, 8 bits, no compression, black is zero, one strip of 2 bytes at
        // offset 134, the orientation, one sample per pixel, one row per strip.
        let mut tiff = b"II*\0\x08\0\0\0\x0a\0".to_vec();
        let entries: [(u16, u16, u32); 10] = [
            (256, 3, 2),
            (257, 3, 1),
            (258, 3, 8),
            (259, 3, 1),
            (262, 3, 1),
            (273, 4, 134),
            (274, 3, 6),
            (277, 3, 1),
            (278, 3, 1),
            (279, 4, 2),
        ];
        for (tag, kind, value) in entries {
            tiff.extend(tag.to_le_bytes());
            tiff.extend(kind.to_le_bytes());
            tiff.extend(1u32.to_le_bytes());
            tiff.extend(value.to_le_bytes());
        }
        tiff.extend([0, 0, 0, 0, 10, 20]);

        for apply_exif_orientation in [false, true] {
            let decoded = ImageDecoder {
                apply_exif_orientation,
                ..Default::default()
            }
            .decode(create_encoded_media_data(tiff.clone()))
            .unwrap();
            assert_eq!(decoded.tensor_info.shape, vec![2, 1, 1]);
            assert_eq!(image_metadata(&decoded).format, Some(ImageFormat::Tiff));
            // SAFETY: nothing else holds the storage.
            let pixels = unsafe { decoded.data.as_slice() }.unwrap();
            assert_eq!(pixels, [10, 20]);
        }
    }

    /// One case of `exif_sources.json`: an image whose orientation is in a place where
    /// image loaders disagree about reading it. `make_exif_sources_fixture.py`, beside that
    /// file, wrote the cases with Pillow 13.0.0 and checked them against the image loader of
    /// vLLM 0.35.0.
    #[derive(Deserialize)]
    struct ExifSourcesCase {
        name: String,
        /// The encoded image, as base64.
        file: String,
        /// `ImageOps.exif_transpose(Image.open(file))`, which vLLM's image loader gives too.
        pillow: RecordedRgb,
        sets: ExifSourcesImages,
    }

    /// The stored image of a case, turned by the orientation that a set of EXIF data reads.
    #[derive(Deserialize)]
    struct ExifSourcesImages {
        vllm_rs: RecordedRgb,
        /// `None` for a file that the `pillow` set refuses.
        pillow: Option<RecordedRgb>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct RecordedRgb {
        width: usize,
        height: usize,
        /// The pixels, as base64.
        rgb: String,
    }

    fn exif_sources_cases() -> Vec<ExifSourcesCase> {
        #[derive(Deserialize)]
        struct Fixture {
            cases: Vec<ExifSourcesCase>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/exif_sources.json"
        )))
        .unwrap();
        assert_eq!(fixture.cases.len(), 13);
        fixture.cases
    }

    /// Decodes the file of `case` and compares the result with `expected`.
    fn assert_decodes_to(decoder: &ImageDecoder, case: &ExifSourcesCase, expected: &RecordedRgb) {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use dynamo_memory::actions::Slice as _;

        let file = STANDARD.decode(&case.file).unwrap();
        let decoded = decoder.decode(create_encoded_media_data(file)).unwrap();
        let name = &case.name;
        assert_eq!(
            decoded.tensor_info.shape,
            vec![expected.height, expected.width, 3],
            "{name}"
        );
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, STANDARD.decode(&expected.rgb).unwrap(), "{name}");
    }

    /// The EXIF turn reads the orientation from the EXIF data that vllm-rs reads. Where that
    /// differs from what Pillow reads, the image is the one recorded for vllm-rs: a PNG
    /// `eXIf` chunk after the pixel data, a legacy PNG text profile, a PNG or WebP block with
    /// the prefix of a JPEG segment and an XMP packet turn nothing, and of two JPEG EXIF
    /// segments the last decides.
    #[test]
    fn test_exif_turn_reads_the_exif_data_of_vllm_rs() {
        let decoder = ImageDecoder {
            apply_exif_orientation: true,
            ..Default::default()
        };
        for case in &exif_sources_cases() {
            assert_decodes_to(&decoder, case, &case.sets.vllm_rs);
        }
    }

    /// A model card names the EXIF data of the turn. With `pillow`, the image is the one that
    /// Pillow shows, and so the one that vLLM's Python image loader gives, also where the
    /// orientation is only in an XMP packet. One case has no image: a PNG whose XMP packet is
    /// compressed. Pillow turns it, and `dynamo-multimodal` does not read a compressed
    /// packet, so the decoder refuses the file. A wrong turn is not sent.
    #[test]
    fn test_exif_turn_reads_the_exif_data_that_the_card_names() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        let decoder = |apply_exif_orientation, exif_sources| ImageDecoder {
            apply_exif_orientation,
            exif_sources,
            ..Default::default()
        };
        let cases = exif_sources_cases();
        let (mut differ, mut refused) = (0, Vec::new());
        for case in &cases {
            let name = &case.name;
            let vllm_rs = decoder(true, CardExifSources::VllmRs);
            assert_decodes_to(&vllm_rs, case, &case.sets.vllm_rs);
            let pillow = decoder(true, CardExifSources::Pillow);
            let Some(expected) = &case.sets.pillow else {
                let file = STANDARD.decode(&case.file).unwrap();
                let error = pillow.decode(create_encoded_media_data(file)).unwrap_err();
                let unsupported = matches!(
                    error.downcast_ref::<MmError>(),
                    Some(MmError::Unsupported { .. })
                );
                assert!(unsupported, "{name}: {error:#}");
                refused.push(name.as_str());
                continue;
            };
            assert_decodes_to(&pillow, case, expected);
            assert_eq!(expected, &case.pillow, "{name}");
            differ += usize::from(expected != &case.sets.vllm_rs);
        }
        // The sets give another image for ten of the thirteen cases, and one is refused.
        assert_eq!(differ, 10);
        assert_eq!(refused, ["xmp_png_compressed_6"]);

        // A set alone turns nothing and refuses nothing: these images are stored 3 wide and
        // 2 high, which is what vllm-rs reads them as.
        let off = decoder(false, CardExifSources::Pillow);
        for name in ["png_exif_after_pixels_6", "xmp_png_compressed_6"] {
            let stored = cases.iter().find(|case| case.name == name).unwrap();
            assert_decodes_to(&off, stored, &stored.sets.vllm_rs);
        }
    }

    #[rstest]
    #[case(3, ImageFormat::Png, 10, 10, 3, ColorType::Rgb8, "RGB PNG")]
    #[case(4, ImageFormat::Png, 25, 30, 4, ColorType::Rgba8, "RGBA PNG")]
    #[case(1, ImageFormat::Png, 8, 12, 1, ColorType::L8, "Grayscale PNG")]
    #[case(3, ImageFormat::Jpeg, 15, 20, 3, ColorType::Rgb8, "RGB JPEG")]
    #[case(3, ImageFormat::Bmp, 12, 18, 3, ColorType::Rgb8, "RGB BMP")]
    #[case(3, ImageFormat::WebP, 8, 8, 3, ColorType::Rgb8, "RGB WebP")]
    fn test_image_decode(
        #[case] input_channels: u32,
        #[case] format: image::ImageFormat,
        #[case] width: u32,
        #[case] height: u32,
        #[case] expected_channels: u32,
        #[case] expected_color_type: ColorType,
        #[case] description: &str,
    ) {
        let decoder = ImageDecoder::default();
        let image_bytes = create_test_image(width, height, input_channels, format);
        let encoded_data = create_encoded_media_data(image_bytes);

        let result = decoder.decode(encoded_data);
        assert!(result.is_ok(), "Failed to decode {}", description);

        let decoded = result.unwrap();
        assert_eq!(
            decoded.tensor_info.shape,
            vec![height as usize, width as usize, expected_channels as usize]
        );
        assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
        match decoded.tensor_info.metadata {
            Some(DecodedMediaMetadata::Image(metadata)) => {
                assert_eq!(metadata.format, Some(format));
                assert_eq!(metadata.color_type, expected_color_type);
            }
            other => panic!("expected image metadata, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_async_image_decode_precomputes_content_hash() {
        let decoder = ImageDecoder::default();
        let image_bytes = create_test_image(4, 4, 3, image::ImageFormat::Png);
        let encoded_data = create_encoded_media_data(image_bytes);

        let decoded = decoder.decode_async(encoded_data).await.unwrap();

        assert!(decoded.content_hash.is_some());
    }

    #[rstest]
    #[case(Some(100), None, 50, 50, ImageFormat::Png, true, "width ok")]
    #[case(Some(50), None, 100, 50, ImageFormat::Jpeg, false, "width too large")]
    #[case(None, Some(100), 50, 100, ImageFormat::Png, true, "height ok")]
    #[case(None, Some(50), 50, 100, ImageFormat::Png, false, "height too large")]
    #[case(None, None, 2000, 2000, ImageFormat::Png, true, "no limits")]
    #[case(None, None, 8000, 8000, ImageFormat::Png, false, "alloc too large")]
    fn test_limits(
        #[case] max_width: Option<u32>,
        #[case] max_height: Option<u32>,
        #[case] width: u32,
        #[case] height: u32,
        #[case] format: image::ImageFormat,
        #[case] should_succeed: bool,
        #[case] test_case: &str,
    ) {
        let decoder = ImageDecoder {
            limits: ImageDecoderLimits {
                max_image_width: max_width,
                max_image_height: max_height,
                max_alloc: Some(DEFAULT_MAX_ALLOC),
            },
            ..Default::default()
        };
        let image_bytes = create_test_image(width, height, 3, format); // RGB
        let encoded_data = create_encoded_media_data(image_bytes);

        let result = decoder.decode(encoded_data);

        if should_succeed {
            assert!(
                result.is_ok(),
                "Should decode successfully for case: {} with format {:?}",
                test_case,
                format
            );
            let decoded = result.unwrap();
            assert_eq!(
                decoded.tensor_info.shape,
                vec![height as usize, width as usize, 3]
            );
            assert_eq!(
                decoded.tensor_info.dtype,
                DataType::UINT8,
                "dtype should be uint8 for case: {}",
                test_case
            );
        } else {
            assert!(
                result.is_err(),
                "Should fail for case: {} with format {:?}",
                test_case,
                format
            );
            let error_msg = result.unwrap_err().to_string();
            assert!(
                error_msg.contains("dimensions") || error_msg.contains("limit"),
                "Error should mention dimension limits, got: {} for case: {}",
                error_msg,
                test_case
            );
        }
    }

    #[rstest]
    #[case(3, image::ImageFormat::Png)]
    fn test_decode_1x1_image(#[case] input_channels: u32, #[case] format: image::ImageFormat) {
        let decoder = ImageDecoder::default();
        let image_bytes = create_test_image(1, 1, input_channels, format);
        let encoded_data = create_encoded_media_data(image_bytes);

        let result = decoder.decode(encoded_data);
        assert!(
            result.is_ok(),
            "Should decode 1x1 image with {} channels in {:?} format successfully",
            input_channels,
            format
        );

        let decoded = result.unwrap();
        assert_eq!(
            decoded.tensor_info.shape.len(),
            3,
            "Should have 3 dimensions"
        );
        assert_eq!(decoded.tensor_info.shape[0], 1, "Height should be 1");
        assert_eq!(decoded.tensor_info.shape[1], 1, "Width should be 1");
        assert_eq!(
            decoded.tensor_info.dtype,
            DataType::UINT8,
            "dtype should be uint8 for {} channels {:?}",
            input_channels,
            format
        );
    }

    #[test]
    fn test_with_runtime_preserves_server_config() {
        let server_limits = ImageDecoderLimits {
            max_image_width: Some(100),
            max_image_height: Some(100),
            max_alloc: Some(1024),
        };
        let server_config = ImageDecoder {
            limits: server_limits.clone(),
            apply_exif_orientation: true,
            exif_sources: CardExifSources::Pillow,
        };

        // Runtime config tries to override limits (should be ignored)
        let runtime_limits = ImageDecoderLimits {
            max_image_width: Some(9999),
            max_image_height: Some(9999),
            max_alloc: Some(999999),
        };
        let runtime_config = ImageDecoder {
            limits: runtime_limits,
            ..Default::default()
        };

        let merged = server_config.with_runtime(Some(&runtime_config));

        // Check that server limits are preserved
        assert_eq!(merged.limits.max_image_width, Some(100));
        assert_eq!(merged.limits.max_image_height, Some(100));
        assert_eq!(merged.limits.max_alloc, Some(1024));
        assert!(merged.apply_exif_orientation);
        assert_eq!(merged.exif_sources, CardExifSources::Pillow);
    }

    #[test]
    fn test_jpeg_enforces_configured_limits() {
        let decoder = ImageDecoder {
            limits: ImageDecoderLimits {
                max_image_width: Some(4),
                max_image_height: None,
                max_alloc: Some(DEFAULT_MAX_ALLOC),
            },
            ..Default::default()
        };
        let image_bytes = create_test_image(8, 8, 3, ImageFormat::Jpeg);
        let error = decoder
            .decode(create_encoded_media_data(image_bytes))
            .expect_err("width limit must reject the JPEG");
        let error_msg = error.to_string();
        assert!(
            error_msg.contains("dimensions") || error_msg.contains("limit"),
            "Error should mention dimension limits, got: {error_msg}"
        );
        assert!(is_limit_exceeded(&error), "{error:#}");
    }

    /// libjpeg-turbo is part of the build, so this runs on every host. Before, the test
    /// skipped where the system had no libturbojpeg.
    #[test]
    fn test_jpeg_pixels_match_pil_vllm_decode() {
        use dynamo_memory::actions::Slice as _;

        let (jpeg_bytes, expected_rgb, width, height) = pil_parity_fixture();

        let decoded_media = ImageDecoder::default()
            .decode(create_encoded_media_data(jpeg_bytes))
            .unwrap();
        assert_eq!(
            decoded_media.tensor_info.shape,
            vec![height as usize, width as usize, 3]
        );
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded_media.data.as_slice() }.unwrap();
        assert_eq!(pixels, expected_rgb);
        match decoded_media.tensor_info.metadata {
            Some(DecodedMediaMetadata::Image(metadata)) => {
                assert_eq!(metadata.format, Some(ImageFormat::Jpeg));
                assert_eq!(metadata.color_type, ColorType::Rgb8);
            }
            other => panic!("expected image metadata, got {other:?}"),
        }
    }

    /// A CMYK JPEG converts to RGB as Pillow converts it. The expected bytes are Pillow 10.2.0
    /// `Image.open(jpeg).convert("RGB")`. Before, libjpeg-turbo declined the file and the
    /// `image` crate converted it.
    #[test]
    fn test_cmyk_jpeg_converts_as_pillow_does() {
        use dynamo_memory::actions::Slice as _;

        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(cmyk_jpeg_fixture()))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![2, 2, 3]);
        let metadata = image_metadata(&decoded);
        assert_eq!(metadata.format, Some(ImageFormat::Jpeg));
        assert_eq!(metadata.color_type, ColorType::Rgb8);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, [255u8, 0, 0].repeat(4));

        // libjpeg-turbo decodes the four CMYK bytes of each pixel, and `max_alloc` counts them.
        let with_max_alloc = |max_alloc| ImageDecoder {
            limits: ImageDecoderLimits {
                max_alloc: Some(max_alloc),
                ..Default::default()
            },
            ..Default::default()
        };
        let error = with_max_alloc(15)
            .decode(create_encoded_media_data(cmyk_jpeg_fixture()))
            .unwrap_err();
        assert!(is_limit_exceeded(&error), "{error:#}");
        with_max_alloc(16)
            .decode(create_encoded_media_data(cmyk_jpeg_fixture()))
            .unwrap();
    }

    #[test]
    fn test_gray_jpeg_keeps_one_channel() {
        let decoder = ImageDecoder::default();
        let image_bytes = create_test_image(8, 9, 1, ImageFormat::Jpeg);
        let decoded = decoder
            .decode(create_encoded_media_data(image_bytes))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![9, 8, 1]);
        match decoded.tensor_info.metadata {
            Some(DecodedMediaMetadata::Image(metadata)) => {
                assert_eq!(metadata.format, Some(ImageFormat::Jpeg));
                assert_eq!(metadata.color_type, ColorType::L8);
            }
            other => panic!("expected image metadata, got {other:?}"),
        }
    }

    /// A JPEG that makes libjpeg-turbo warn is refused: there is no second JPEG decoder to
    /// fall back to. Here the file ends inside its pixel data.
    #[test]
    fn test_jpeg_with_a_libjpeg_warning_is_refused() {
        let (mut jpeg_bytes, ..) = pil_parity_fixture();
        jpeg_bytes.truncate(jpeg_bytes.len() - 100);
        let error = ImageDecoder::default()
            .decode(create_encoded_media_data(jpeg_bytes))
            .unwrap_err();
        assert!(is_invalid_input(&error), "{error:#}");
    }

    /// A progressive JPEG decodes to Pillow's pixels up to 500 scans, the limit of
    /// libjpeg-turbo, and is refused over it with no fallback. The JPEG is Pillow 10.2.0
    /// `save(f, "JPEG", quality=85, progressive=True)` of a 16x12 gradient; the RGB fixture is
    /// its `Image.open(f).convert("RGB")`.
    #[test]
    fn test_jpeg_over_the_scan_limit_is_refused() {
        use dynamo_memory::actions::Slice as _;

        let jpeg = media_fixture!("progressive_16x12.jpg.b64");
        let scans = jpeg.windows(2).filter(|marker| *marker == [0xff, 0xda]);
        assert_eq!(scans.count(), 10);
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(jpeg.clone()))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![12, 16, 3]);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, media_fixture!("progressive_16x12.rgb.b64"));

        // The same file with its last scan 500 more times.
        let last_scan = jpeg
            .windows(2)
            .rposition(|marker| marker == [0xff, 0xda])
            .unwrap();
        let (body, end_of_image) = jpeg.split_at(jpeg.len() - 2);
        assert_eq!(end_of_image, [0xff, 0xd9]);
        let mut many_scans = body.to_vec();
        for _ in 0..500 {
            many_scans.extend(&body[last_scan..]);
        }
        many_scans.extend(end_of_image);
        let error = ImageDecoder::default()
            .decode(create_encoded_media_data(many_scans))
            .unwrap_err();
        assert!(is_limit_exceeded(&error), "{error:#}");
    }

    /// WebP decodes with libwebp, as Pillow decodes it. The file is Pillow 10.2.0
    /// `save(f, "WEBP", quality=80)` of an 8x6 RGBA gradient (VP8X, ALPH and VP8 chunks); the
    /// RGBA fixture is its `Image.open(f).convert("RGBA")`, on libwebp 1.3.2.
    #[test]
    fn test_webp_decodes_as_libwebp_does() {
        use dynamo_memory::actions::Slice as _;

        let webp = media_fixture!("lossy_alpha_8x6.webp.b64");
        let rgba = media_fixture!("lossy_alpha_8x6.rgba.b64");
        // The second file has an ALPH chunk that its VP8X header does not flag. libwebp, and
        // so Pillow, gives RGBA with every alpha at 255. image-webp, which decoded WebP here
        // before, gave RGB.
        let mut unflagged = webp.clone();
        assert_eq!(&unflagged[12..16], b"VP8X");
        assert_eq!(unflagged[20] & 0x10, 0x10);
        unflagged[20] &= !0x10;
        let mut opaque = rgba.clone();
        opaque.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 255);

        for (bytes, expected) in [(webp, rgba), (unflagged, opaque)] {
            let decoded = ImageDecoder::default()
                .decode(create_encoded_media_data(bytes))
                .unwrap();
            assert_eq!(decoded.tensor_info.shape, vec![6, 8, 4]);
            let metadata = image_metadata(&decoded);
            assert_eq!(metadata.format, Some(ImageFormat::WebP));
            assert_eq!(metadata.color_type, ColorType::Rgba8);
            // SAFETY: nothing else holds the storage.
            let pixels = unsafe { decoded.data.as_slice() }.unwrap();
            assert_eq!(pixels, expected);
        }
    }

    /// The first frame of an animated WebP, as Pillow decodes it. libwebp's animation decoder
    /// holds three RGBA canvases, and `max_alloc` counts them: 192 bytes for a 4x4 animation
    /// whose output is 48 bytes. The file is Pillow 10.2.0 `save(f, "WEBP", save_all=True,
    /// append_images=[...], lossless=True)` of two 4x4 RGB frames; the RGB fixture is its
    /// `Image.open(f).convert("RGB")`.
    #[test]
    fn test_animated_webp_counts_three_canvases() {
        use dynamo_memory::actions::Slice as _;

        let webp = media_fixture!("animated_4x4.webp.b64");
        let with_max_alloc = |max_alloc| ImageDecoder {
            limits: ImageDecoderLimits {
                max_alloc: Some(max_alloc),
                ..Default::default()
            },
            ..Default::default()
        };
        let decoded = with_max_alloc(192)
            .decode(create_encoded_media_data(webp.clone()))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![4, 4, 3]);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, media_fixture!("animated_4x4.rgb.b64"));

        let error = with_max_alloc(191)
            .decode(create_encoded_media_data(webp))
            .unwrap_err();
        assert!(is_limit_exceeded(&error), "{error:#}");
    }

    /// A GIF takes Pillow's canvas and Pillow's mode. The expected pixels are Pillow 12.3.0
    /// `Image.open(gif)`: mode `P`, so `convert("RGB")` without a transparent index and
    /// `convert("RGBA")` with one. The `image` crate's GIF reader, which decoded GIFs here
    /// before, gave RGBA always, kept the screen size and filled it with transparent black.
    #[test]
    fn test_gif_canvas_follows_pillow() {
        use dynamo_memory::actions::Slice as _;

        const FILL: [u8; 3] = [200, 100, 50];
        const FRAME: [u8; 3] = [10, 20, 30];

        // A 2x2 frame at (1, 1) of a 4x4 screen: palette index 0 around the frame.
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(gif(
                (4, 4),
                (2, 2),
                (1, 1),
                &[1, 1, 1, 1],
            )))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![4, 4, 3]);
        let metadata = image_metadata(&decoded);
        assert_eq!(metadata.format, Some(ImageFormat::Gif));
        assert_eq!(metadata.color_type, ColorType::Rgb8);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        let expected: Vec<u8> = (0..16)
            .flat_map(|at| match (at % 4, at / 4) {
                (1 | 2, 1 | 2) => FRAME,
                _ => FILL,
            })
            .collect();
        assert_eq!(pixels, expected);

        // The same frame with index 0 transparent: the fill around the frame is that index,
        // with alpha 0.
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(gif_with(
                COLORS,
                Some(0),
                (4, 4),
                (2, 2),
                (1, 1),
                &[1, 1, 1, 1],
            )))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![4, 4, 4]);
        assert_eq!(image_metadata(&decoded).color_type, ColorType::Rgba8);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        let expected: Vec<u8> = (0..16)
            .flat_map(|at| match (at % 4, at / 4) {
                (1 | 2, 1 | 2) => [10, 20, 30, 255],
                _ => [200, 100, 50, 0],
            })
            .collect();
        assert_eq!(pixels, expected);

        // A 2x2 frame on a 1x1 screen: the canvas grows to hold the frame.
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(gif(
                (1, 1),
                (2, 2),
                (0, 0),
                &[1, 0, 0, 1],
            )))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![2, 2, 3]);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, [FRAME, FILL, FILL, FRAME].concat());
    }

    /// The channels are those of the mode that Pillow opens the file in. Each expectation is
    /// Pillow 12.3.0 `Image.open(f)` under the rule of `decode_channels`: `tobytes()` for the
    /// modes `L`, `LA`, `RGB` and `RGBA`, else the conversion that the case names. The
    /// decoder that this crate had before gave the channels of the `image` crate.
    #[rstest]
    // Mode `P`: `convert("RGB")`. Before: RGBA with every alpha at 255.
    #[case::gif_without_a_transparent_index(
        gif((2, 2), (2, 2), (0, 0), &[1, 0, 0, 1]),
        ImageFormat::Gif,
        ColorType::Rgb8,
        (2, 2),
        &[10, 20, 30, 200, 100, 50, 200, 100, 50, 10, 20, 30]
    )]
    // Mode `P` with a `transparency` entry: `convert("RGBA")`.
    #[case::gif_with_a_transparent_index(
        gif_with(COLORS, Some(0), (2, 2), (2, 2), (0, 0), &[1, 0, 0, 1]),
        ImageFormat::Gif,
        ColorType::Rgba8,
        (2, 2),
        &[10, 20, 30, 255, 200, 100, 50, 0, 200, 100, 50, 0, 10, 20, 30, 255]
    )]
    // A color table that is the gray ramp: mode `L`. Before: RGBA.
    #[case::gif_gray_ramp(
        gif_with(GRAY_RAMP, None, (2, 2), (2, 2), (0, 0), &[1, 0, 0, 1]),
        ImageFormat::Gif,
        ColorType::L8,
        (2, 2),
        &[1, 0, 0, 1]
    )]
    // Mode `L` with a `transparency` entry: `convert("LA")`. Before: RGBA.
    #[case::gif_gray_ramp_with_a_transparent_index(
        gif_with(GRAY_RAMP, Some(0), (2, 2), (2, 2), (0, 0), &[1, 0, 0, 1]),
        ImageFormat::Gif,
        ColorType::La8,
        (2, 2),
        &[1, 255, 0, 0, 0, 0, 1, 255]
    )]
    // A 1-bit BMP with a black and white palette: mode `1`, `convert("L")`. Before: RGB. The
    // file is `black_white_1bit_12x8.bmp` of the `decode_channels` parity table of
    // `dynamo-multimodal`.
    #[case::bmp_black_and_white(
        base64_bytes(
            "Qk1eAAAAAAAAAD4AAAAoAAAADAAAAAgAAAABAAEAAAAAACAAAAATCwAAEwsAAAIAAAAAAAAAAAAAAP///wA0cAAAT0AAAKVwAADe8AAAFPAAAIjQAADf4AAAmUAAAA=="
        ),
        ImageFormat::Bmp,
        ColorType::L8,
        (12, 8),
        &[
            255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 0, 255, 255, 0, 255, 255, 255, 255, 255,
            255, 255, 255, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 255, 0, 0, 0, 255, 0, 255,
            0, 0, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 255, 255, 255,
            255, 0, 255, 0, 0, 255, 0, 255, 0, 255, 255, 255, 0, 255, 0, 0, 255, 255, 255, 255,
            0, 255, 0, 0, 0, 0, 255, 255, 0, 255, 0, 0, 0, 255, 255, 255
        ]
    )]
    // A 16-bit gray PNG with the samples 44, 300 and 255 and a `tRNS` key of 300: mode
    // `I;16` with a `transparency` entry, `convert("LA")`. Pillow compares the 8-bit pixel
    // with the low byte of the key (44), so the first pixel is transparent. Before, the
    // pixel whose whole sample is 300 was. The file is `gray16_trns_low_byte_3x1.png` of
    // the same table.
    #[case::png_sixteen_bit_key_matches_the_low_byte(
        base64_bytes(
            "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAAAAABuG5crAAAAAnRSTlMBLF1QkJoAAAAPSURBVHicY2DQYdRh+A8AAmoBWYWWFFoAAAAASUVORK5CYII="
        ),
        ImageFormat::Png,
        ColorType::La8,
        (3, 1),
        &[44, 0, 255, 255, 255, 255]
    )]
    // A 16-bit gray PNG with alpha: Pillow has no 16-bit mode for it and opens it as `RGBA`,
    // with the high byte of each sample. Before: gray with alpha, two channels. The file is
    // `la16_edges_3x1.png` of the same table.
    #[case::png_sixteen_bit_gray_with_alpha(
        base64_bytes(
            "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAQAAADheQB8AAAAFUlEQVR4nGMoNWBgYDjx/z8jQwMDABkKA+2nh8FBAAAAAElFTkSuQmCC"
        ),
        ImageFormat::Png,
        ColorType::Rgba8,
        (3, 1),
        &[117, 117, 117, 0, 0, 0, 0, 255, 1, 1, 1, 128]
    )]
    fn test_channels_follow_the_mode_that_pillow_opens(
        #[case] bytes: Vec<u8>,
        #[case] format: ImageFormat,
        #[case] color_type: ColorType,
        #[case] size: (usize, usize),
        #[case] pillow: &[u8],
    ) {
        use dynamo_memory::actions::Slice as _;

        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(bytes))
            .unwrap();
        let (width, height) = size;
        let channels = usize::from(color_type.channel_count());
        assert_eq!(decoded.tensor_info.shape, vec![height, width, channels]);
        let metadata = image_metadata(&decoded);
        assert_eq!(metadata.format, Some(format));
        assert_eq!(metadata.color_type, color_type);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, pillow);
    }

    /// Where Pillow reads a file otherwise than the file is written, the worker gets Pillow's
    /// image, because that is what its own loader would work on. Each value is the XXH3-64
    /// (python-xxhash 4.1.0) of the bytes that Pillow 12.3.0 gives under the rule of
    /// `decode_channels` for mode `P` with a `transparency` entry: `convert("RGBA")` of
    /// `Image.open(f)` for the two PNGs, and of the copy that `ImageOps.exif_transpose`
    /// returns for the GIF (Pillow reports the opened GIF as mode `L` while it holds a
    /// palette image; the copy has mode `P`). They are files of the `decode_channels` parity
    /// table of `dynamo-multimodal`, which records the same bytes by their SHA-256. The
    /// decoder that this crate had before gave the file's reading.
    #[rstest]
    // A palette PNG whose `tRNS` chunk follows the pixel data. Pillow keeps the last `tRNS`
    // chunk, before or after the pixel data. Before: RGB, because the `png` crate reads the
    // chunk only before the pixel data. The file is `palette_trns_after_idat_12x8.png`.
    #[case::png_palette_trns_after_the_pixel_data(
        base64_bytes(
            "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAIAgMAAACwivZiAAAADFBMVEUTDhJpDw++CSL/ASvMPqzeAAAAK0lEQVR4nAEgAN//AOuNQADPz5YAxjAAANVIuwCkgn8At8X8AKvpDQDIwuvj0Q7uT7fIDAAAAAN0Uk5T/wBaz1BI2QAAAABJRU5ErkJggg=="
        ),
        ImageFormat::Png,
        0xb741_53bb_42a4_62c3
    )]
    // A palette PNG whose `tRNS` chunk is the bytes `00 0A`: alpha 0 for the first entry
    // and 10 for the second. Pillow takes a chunk of `FF` bytes around one `00` byte as one
    // transparent entry, and its pattern also matches before a final `0A`, so the second
    // entry is opaque. The file is `palette_trns_zero_newline_12x8.png`.
    #[case::png_palette_trns_that_ends_in_a_newline(
        base64_bytes(
            "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAIAgMAAACwivZiAAAADFBMVEUTDhJpDw++CSL/ASvMPqzeAAAAAnRSTlMACpZGJCYAAAArSURBVHicASAA3/8A641AAM/PlgDGMAAA1Ui7AKSCfwC3xfwAq+kNAMjC6+PRDu5Pt8gMAAAAAElFTkSuQmCC"
        ),
        ImageFormat::Png,
        0x4393_af94_e151_74bd
    )]
    // A GIF frame whose own color table is the gray ramp, in a file with a global table of
    // colors and a transparent index. Pillow paints the frame with the global table. The
    // file is `local_ramp_transparent_12x8.gif`.
    #[case::gif_gray_ramp_frame_table_beside_a_global_table(
        media_fixture!("local_ramp_transparent_12x8.gif.b64"),
        ImageFormat::Gif,
        0x18b0_e460_d830_d0ee
    )]
    fn test_pixels_follow_pillow_where_it_departs_from_the_file(
        #[case] bytes: Vec<u8>,
        #[case] format: ImageFormat,
        #[case] pillow_xxh3: u64,
    ) {
        use dynamo_memory::actions::Slice as _;

        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(bytes))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![8, 12, 4]);
        let metadata = image_metadata(&decoded);
        assert_eq!(metadata.format, Some(format));
        assert_eq!(metadata.color_type, ColorType::Rgba8);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(xxhash_rust::xxh3::xxh3_64(pixels), pillow_xxh3);
    }

    /// A GIF pixel whose index is past the color table is refused.
    #[test]
    fn test_gif_index_past_the_color_table_is_refused() {
        let error = ImageDecoder::default()
            .decode(create_encoded_media_data(gif(
                (2, 2),
                (2, 2),
                (0, 0),
                &[1, 3, 1, 1],
            )))
            .unwrap_err();
        assert!(is_invalid_input(&error), "{error:#}");
    }

    /// The formats past JPEG, PNG, WebP, GIF and BMP that Pillow opens and the `image` crate
    /// reads still decode.
    #[rstest]
    #[case(ImageFormat::Tiff, 3, ColorType::Rgb8)]
    #[case(ImageFormat::Pnm, 3, ColorType::Rgb8)]
    #[case(ImageFormat::Qoi, 3, ColorType::Rgb8)]
    fn test_other_formats_decode(
        #[case] format: ImageFormat,
        #[case] channels: usize,
        #[case] color_type: ColorType,
    ) {
        use dynamo_memory::actions::Slice as _;

        let bytes = create_test_image(5, 4, 3, format);
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(bytes))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![4, 5, channels]);
        let metadata = image_metadata(&decoded);
        assert_eq!(metadata.format, Some(format));
        assert_eq!(metadata.color_type, color_type);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert!(pixels.iter().all(|&sample| sample == 128));
    }

    /// A format with no Pillow reference is refused. Pillow 12.3.0 `Image.open` raises
    /// `UnidentifiedImageError` for farbfeld, Radiance HDR and OpenEXR, so a worker that
    /// loads the file itself refuses it too. `dynamo-multimodal` does not decode DDS, because
    /// the `image` crate's DDS decoder gives other pixels than Pillow's. The decoder that
    /// this crate had before decoded all four.
    #[rstest]
    // The magic, the width and the height, then 20 pixels of four big-endian samples.
    #[case::farbfeld(
        [
            b"farbfeld\0\0\0\x05\0\0\0\x04".as_slice(),
            [128, 7].repeat(4 * 20).as_slice()
        ]
        .concat()
    )]
    // One row of two pixels.
    #[case::radiance_hdr(
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n\x80\x40\x20\x81\x0a\xc8\x5a\x80".to_vec()
    )]
    #[case::openexr(b"\x76\x2f\x31\x01\x02\0\0\0\0\0\0\0\0\0\0\0".to_vec())]
    #[case::dds([b"DDS ".as_slice(), [0; 124].as_slice()].concat())]
    fn test_formats_without_a_pillow_reference_are_refused(#[case] bytes: Vec<u8>) {
        let error = ImageDecoder::default()
            .decode(create_encoded_media_data(bytes))
            .unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<MmError>(),
                Some(MmError::Unsupported { .. })
            ),
            "{error:#}"
        );
    }

    /// A file that Pillow reads otherwise than it is written, in a way that
    /// `dynamo-multimodal` does not follow, is refused. A worker that loads such a file itself
    /// gets an error or other pixels than the file holds, so the frontend has no image to send
    /// in its place. The error is the crate's `Unsupported` and carries no class, so the media
    /// loader answers 400 with its fixed message. The decoder that this crate had before
    /// decoded all three. They are files of the `decode_channels` parity table of
    /// `dynamo-multimodal`, which records what Pillow 12.3.0 does with each.
    #[rstest]
    // A PNG with a text chunk named `interlace` before the pixel data. Pillow reads the text
    // back as its switch for interlaced rows, and its `load()` fails on the plain rows of
    // this file ("unrecognized data stream contents"). The file is `interlace_text_12x8.png`.
    #[case::png_text_chunk_named_interlace(base64_bytes(
        "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAICAIAAABChommAAAAC3RFWHRpbnRlcmxhY2UAMa0d2pkAAAEzSURBVHicASgB1/4AFgcGIhYQNA0gTwgoXAJEixdSogtbsgphygd10QV29hSX/xePABMsLRkpNTQzTVI7R2c1VIIuaZgrfLgner8njtkpmO4zs/8mvQAQWz8bSFk3TmRSVGZfXHZ1XoWWV5OzXpfBYLjXTrr6T7z/TM8AGHVuJW5lQYR3SXuLZnWPe3mumoO9sXm4y3DI23jQ9Hnm/3fmAAaehCCamUCapFKppG6ktHySu6Cc2raU3MGh5N+Y7uid//+nFgAPvJort6Y7vrBby81fw8yHzeeWyeOwu/66t//YxhPouSH/wyQAD9+9IO7CNfHJRe3jZenrhOX2lPL/seIaytso2fEp9u9H/9xCABj/3xv/4TD/60X/9WX//37/JI7/JrL/Jr3/NN3/SvL/Vv//ccAMnBE2cvBjAAAAAElFTkSuQmCC"
    ))]
    // A BMP with four bits per pixel whose palette is the gray ramp. Pillow opens it in mode
    // `L` and reads a byte for each pixel: its `load()` fails on this file ("codec
    // configuration error"), and it reads two pixels as one where the rows are long enough.
    // The file is `gray_palette4_12x8.bmp`.
    #[case::bmp_four_bit_gray_ramp(base64_bytes(
        "Qk22AAAAAAAAAHYAAAAoAAAADAAAAAgAAAABAAQAAAAAAEAAAAATCwAAEwsAABAAAAAAAAAAAAAAAAEBAQACAgIAAwMDAAQEBAAFBQUABgYGAAcHBwAICAgACQkJAAoKCgALCwsADAwMAA0NDQAODg4ADw8PAInlqbJnTgAAa/0nRyEYAACoPB1oEMIAAHRbINxJqwAAsBGFyObPAACIAQuL6JMAAGVXIdbBzQAAgtHPLM+aAAA="
    ))]
    // A palette PNG whose `tRNS` chunk follows the pixel data and has five entries for a
    // palette of four. Pillow uses its alpha values. The `png` crate, which decodes the
    // pixels, drops a chunk with more entries than the palette. The file is
    // `palette_trns_long_after_idat_12x8.png`.
    #[case::png_late_trns_longer_than_the_palette(base64_bytes(
        "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAIAgMAAACwivZiAAAADFBMVEUTDhJpDw++CSL/ASvMPqzeAAAAK0lEQVR4nAEgAN//AOuNQADPz5YAxjAAANVIuwCkgn8At8X8AKvpDQDIwuvj0Q7uT7fIDAAAAAV0Uk5T/wBaBwO/bK0mAAAAAElFTkSuQmCC"
    ))]
    fn test_files_that_pillow_reads_otherwise_are_refused(#[case] bytes: Vec<u8>) {
        let error = ImageDecoder::default()
            .decode(create_encoded_media_data(bytes))
            .unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<MmError>(),
                Some(MmError::Unsupported { .. })
            ),
            "{error:#}"
        );
        assert!(
            error
                .chain()
                .all(|cause| cause.downcast_ref::<DynamoError>().is_none()),
            "{error:#}"
        );
    }

    /// The descriptor names the container and the channels by the `image` crate's variant
    /// names. `dynamo-multimodal` uses the same names for its own enums.
    #[test]
    fn test_metadata_keeps_the_image_crate_names() {
        for source in [
            SourceFormat::Jpeg,
            SourceFormat::Png,
            SourceFormat::WebP,
            SourceFormat::Gif,
            SourceFormat::Bmp,
            SourceFormat::Tiff,
            SourceFormat::Ico,
            SourceFormat::Pnm,
            SourceFormat::Qoi,
        ] {
            let format = image_format(source).unwrap();
            assert_eq!(format!("{format:?}"), format!("{source:?}"));
        }
        for pixel_format in [
            PixelFormat::L8,
            PixelFormat::La8,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
        ] {
            let named = color_type(pixel_format);
            assert_eq!(format!("{named:?}"), format!("{pixel_format:?}"));
            assert_eq!(usize::from(named.channel_count()), pixel_format.channels());
        }
    }

    /// A host fault is a 500. Every other failure carries no class, and the media loader
    /// answers it with 400 and its fixed message.
    #[test]
    fn test_only_a_host_fault_is_an_internal_error() {
        let error = decode_error(MmError::internal("jpeg: cannot allocate the pixel buffer"));
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("a host fault is classified");
        assert_eq!(dynamo_error.error_type(), ErrorType::Internal);

        for error in [
            MmError::invalid_input("broken"),
            MmError::unsupported("no decoder"),
            MmError::limit_exceeded("too large"),
        ] {
            let error = decode_error(error);
            assert!(
                error
                    .chain()
                    .all(|cause| cause.downcast_ref::<DynamoError>().is_none())
            );
        }

        // Bytes that are no image, and an image format with no decoder (AVIF).
        for bytes in [&b"not an image"[..], &b"\0\0\0\x1cftypavif\0\0\0\0"[..]] {
            let error = ImageDecoder::default()
                .decode(create_encoded_media_data(bytes.to_vec()))
                .unwrap_err();
            assert!(error.downcast_ref::<MmError>().is_some(), "{error:#}");
        }
    }

    /// Encoded 16-bit PNGs decode to the pixels that Pillow's `convert("RGB")` gives. The PNGs
    /// come from pypng; the expected bytes from Pillow 11.3.0 `Image.open(png).convert("RGB")`.
    /// The channel count is that of the mode that Pillow opens the PNG in: gray with alpha is
    /// `RGBA` at 16 bits, so four channels, where the `image` crate gives two.
    #[rstest]
    #[case::grey(
        "iVBORw0KGgoAAAANSUhEUgAAAAUAAAABEAAAAABjBedsAAAAE0lEQVR4nGNgYGD4z8hQavD/PwAMawOk1Qn3MgAAAABJRU5ErkJggg==",
        1,
        &[0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]
    )]
    #[case::grey_with_trns_key(
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAAAAABuG5crAAAAAnRSTlMAyOMsh7oAAAAPSURBVHicYyg1YDjx/z8ACQoDbMNVpCIAAAAASUVORK5CYII=",
        2,
        &[255, 255, 255, 200, 200, 200, 255, 255, 255]
    )]
    #[case::grey_alpha(
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAQAAADheQB8AAAAFUlEQVR4nGMoNWBgYDjx/z8jQwMDABkKA+2nh8FBAAAAAElFTkSuQmCC",
        4,
        &[117, 117, 117, 0, 0, 0, 1, 1, 1]
    )]
    #[case::rgb(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABEAIAAAAr0DSeAAAAFUlEQVR4nGNg/P+fgeH/q4T6/wwNACjSBkc6FpyfAAAAAElFTkSuQmCC",
        3,
        &[1, 255, 0, 234, 127, 0]
    )]
    #[case::rgba(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABEAYAAACksqPJAAAAGklEQVR4nGNg/P+fgeF/A8OrhPr/DA3//wMAQ1sIxQ74P4cAAAAASUVORK5CYII=",
        4,
        &[1, 255, 0, 234, 127, 0]
    )]
    fn test_sixteen_bit_png_matches_pillow_rgb(
        #[case] png_b64: &str,
        #[case] channels: usize,
        #[case] pillow_rgb: &[u8],
    ) {
        use base64::{Engine as _, engine::general_purpose};
        use dynamo_memory::actions::Slice as _;

        let png = general_purpose::STANDARD.decode(png_b64).unwrap();
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(png))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape[2], channels);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        // Pillow's convert("RGB") repeats a grey sample and drops alpha.
        let rgb: Vec<u8> = pixels
            .chunks(channels)
            .flat_map(|pixel| match channels {
                1 | 2 => [pixel[0]; 3],
                _ => [pixel[0], pixel[1], pixel[2]],
            })
            .collect();
        assert_eq!(rgb, pillow_rgb);
    }

    /// A 16-bit greyscale PNG with samples 100 and 0 and a `tRNS` key of 0. The expected bytes are
    /// Pillow 13.0.0 `Image.open(png).convert("LA")`.
    #[test]
    fn test_sixteen_bit_grey_png_keeps_trns_key_as_alpha() {
        use base64::{Engine as _, engine::general_purpose};
        use dynamo_memory::actions::Slice as _;

        let png = general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAAIAAAABEAAAAACB2fwVAAAAAnRSTlMAAHaTzTgAAAANSURBVHicY2BIYWAAAAExAGWBdOoNAAAAAElFTkSuQmCC")
            .unwrap();
        let decoded = ImageDecoder::default()
            .decode(create_encoded_media_data(png))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![1, 2, 2]);
        // SAFETY: nothing else holds the storage.
        let pixels = unsafe { decoded.data.as_slice() }.unwrap();
        assert_eq!(pixels, [100, 255, 0, 0]);
    }

    fn is_limit_exceeded(error: &anyhow::Error) -> bool {
        matches!(
            error.downcast_ref::<MmError>(),
            Some(MmError::LimitExceeded { .. })
        )
    }

    fn is_invalid_input(error: &anyhow::Error) -> bool {
        matches!(
            error.downcast_ref::<MmError>(),
            Some(MmError::InvalidInput { .. })
        )
    }

    fn image_metadata(decoded: &DecodedMediaData) -> ImageMetadata {
        match decoded.tensor_info.metadata {
            Some(DecodedMediaMetadata::Image(metadata)) => metadata,
            ref other => panic!("expected image metadata, got {other:?}"),
        }
    }

    fn base64_bytes(encoded: &str) -> Vec<u8> {
        use base64::{Engine as _, engine::general_purpose};

        general_purpose::STANDARD.decode(encoded).unwrap()
    }

    /// The color table of [`gif`].
    const COLORS: [[u8; 3]; 2] = [[200, 100, 50], [10, 20, 30]];
    /// A color table whose entries are the grays of their own index, which Pillow opens in
    /// mode `L`.
    const GRAY_RAMP: [[u8; 3]; 2] = [[0, 0, 0], [1, 1, 1]];

    /// A GIF of one frame with a global table of two colors, (200, 100, 50) and (10, 20, 30).
    /// `indices` are the pixels of the frame. Written by hand, because the frame can then sit
    /// anywhere on the screen and name any index.
    fn gif(screen: (u16, u16), frame: (u16, u16), offset: (u16, u16), indices: &[u8]) -> Vec<u8> {
        gif_with(COLORS, None, screen, frame, offset, indices)
    }

    /// [`gif`] with the global table `colors`, and with a Graphic Control Extension that makes
    /// the index `transparent` transparent.
    fn gif_with(
        colors: [[u8; 3]; 2],
        transparent: Option<u8>,
        screen: (u16, u16),
        frame: (u16, u16),
        offset: (u16, u16),
        indices: &[u8],
    ) -> Vec<u8> {
        let mut gif = b"GIF89a".to_vec();
        gif.extend(screen.0.to_le_bytes());
        gif.extend(screen.1.to_le_bytes());
        gif.extend([0x80, 0, 0]); // A global color table of two entries.
        gif.extend(colors.concat());
        if let Some(index) = transparent {
            // Four bytes: the transparency flag, no delay, the index.
            gif.extend([0x21, 0xf9, 4, 1, 0, 0, index, 0]);
        }
        gif.push(0x2c);
        for value in [offset.0, offset.1, frame.0, frame.1] {
            gif.extend(value.to_le_bytes());
        }
        gif.extend([0, 2]); // No local color table; LZW codes start at 3 bits.
        // Code 4 clears the LZW table and code 5 ends the data. A clear before each pixel
        // keeps every code 3 bits wide.
        let codes = indices.iter().flat_map(|&index| [4, index]).chain([5]);
        let (mut bits, mut count, mut data) = (0u32, 0, Vec::new());
        for code in codes {
            bits |= u32::from(code) << count;
            count += 3;
            while count >= 8 {
                data.push(bits as u8);
                bits >>= 8;
                count -= 8;
            }
        }
        if count > 0 {
            data.push(bits as u8);
        }
        gif.push(data.len() as u8);
        gif.extend(data);
        gif.extend([0, 0x3b]);
        gif
    }

    fn pil_parity_fixture() -> (Vec<u8>, Vec<u8>, u32, u32) {
        use base64::{Engine as _, engine::general_purpose};

        const WIDTH: u32 = 17;
        const HEIGHT: u32 = 11;
        // JPEG generated from a deterministic RGB gradient with Pillow
        // quality=87/subsampling=2; RGB fixture is Pillow convert("RGB").
        const JPEG_B64: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/pil_parity_17x11.jpg.b64"
        ));
        const RGB_B64: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/pil_parity_17x11.rgb.b64"
        ));

        let jpeg_bytes = general_purpose::STANDARD.decode(JPEG_B64.trim()).unwrap();
        let expected_rgb = general_purpose::STANDARD.decode(RGB_B64.trim()).unwrap();
        assert_eq!(expected_rgb.len(), (WIDTH * HEIGHT * 3) as usize);

        (jpeg_bytes, expected_rgb, WIDTH, HEIGHT)
    }

    fn cmyk_jpeg_fixture() -> Vec<u8> {
        use base64::{Engine as _, engine::general_purpose};

        // Pillow-generated 2x2 CMYK JPEG; TurboJPEG reports TJCS_CMYK.
        const JPEG_B64: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/cmyk_2x2.jpg.b64"
        ));
        general_purpose::STANDARD.decode(JPEG_B64.trim()).unwrap()
    }
}
