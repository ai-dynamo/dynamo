# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate `exif_sources.json`: images whose orientation sits where image
loaders disagree about reading it, with the image that Pillow shows for each.

The frontend turns a decoded image by its EXIF orientation when a worker asks
for it, and the worker names the EXIF data to read (`exif_sources` of the model
card's media decoder): `vllm_rs`, or `pillow` for a worker whose engine loads
images with Pillow, as vLLM's Python image loader does
(`ImageOps.exif_transpose` in `normalize_image`). The frontend's image decoder
tests read this file and check each set against the image recorded here.

Each case holds:

- `file`: the encoded image.
- `pillow`: `ImageOps.exif_transpose(Image.open(file))` as RGB. With vLLM
  installed, the script also checks that vLLM's image loader
  (`ImageMediaIO(image_mode="RGB").load_bytes`) gives the same image.
- `sets`: for each set, the orientation it reads from the file, and the stored
  image turned by it. The orientations are the rule of each set as
  `dynamo-multimodal` documents it (`image::decode::ExifSources`). The `pillow`
  set reads what Pillow reads, `tiff:Orientation` of an XMP packet included,
  which Pillow takes when the EXIF data has no orientation. The script refuses
  to write a file in which the `pillow` set and Pillow disagree.
- One case has no image for the `pillow` set (`null`): a PNG whose XMP packet
  is compressed. Pillow inflates the packet and turns the image;
  `dynamo-multimodal` does not read a compressed packet and refuses the file.

Regenerate (the committed file was written with Pillow 13.0.0 and checked
against vLLM 0.35.0):

    python3 make_exif_sources_fixture.py
"""

import base64
import json
import struct
import zlib
from io import BytesIO
from pathlib import Path

import PIL
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

OUTPUT = Path(__file__).with_name("exif_sources.json")

# The transpose that Pillow's `ImageOps.exif_transpose` applies for each
# orientation.
TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def tiff_block(orientation: int) -> bytes:
    """A little-endian TIFF block whose only tag is Orientation."""
    return struct.pack("<2sHIHHHIHHI", b"II", 42, 8, 1, 0x0112, 3, 1, orientation, 0, 0)


def exif(orientation: int) -> Image.Exif:
    block = Image.Exif()
    block[0x0112] = orientation
    return block


def xmp(orientation: int) -> bytes:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" '
        f'tiff:Orientation="{orientation}"/>'
        "</rdf:RDF></x:xmpmeta>"
    ).encode()


def png_xmp(orientation: int, compressed: bool = False) -> PngInfo:
    info = PngInfo()
    info.add_itxt("XML:com.adobe.xmp", xmp(orientation).decode(), zip=compressed)
    return info


def small_image() -> Image.Image:
    """3 wide and 2 high, every pixel another color."""
    image = Image.new("RGB", (3, 2))
    for y in range(2):
        for x in range(3):
            image.putpixel((x, y), (10 + 60 * x, 20 + 100 * y, 200 - 30 * x))
    return image


def gradient_image() -> Image.Image:
    """16 wide and 8 high, for JPEG."""
    image = Image.new("RGB", (16, 8))
    for y in range(8):
        for x in range(16):
            image.putpixel((x, y), (16 * x, 32 * y, 255 - 8 * x - 16 * y))
    return image


def save(image: Image.Image, format: str, **options) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    chunks, at = [], 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        chunks.append((data[at + 4 : at + 8], data[at + 8 : at + 8 + length]))
        at += 12 + length
    return chunks


def png(chunks: list[tuple[bytes, bytes]]) -> bytes:
    out = b"\x89PNG\r\n\x1a\n"
    for kind, payload in chunks:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        out += struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)
    return out


def png_with(before_idat=(), after_idat=()) -> bytes:
    """The small image as a PNG with extra chunks before or after its pixels."""
    out = []
    for kind, payload in png_chunks(save(small_image(), "PNG")):
        if kind == b"IDAT":
            out.extend(before_idat)
            before_idat = ()
        if kind == b"IEND":
            out.extend(after_idat)
        out.append((kind, payload))
    return png(out)


def raw_profile(block: bytes) -> bytes:
    """The text chunk that ImageMagick writes for an EXIF profile."""
    text = "\nexif\n%8d\n%s\n" % (len(block), block.hex())
    return b"Raw profile type exif\0" + text.encode("latin-1")


def webp_with_exif(payload: bytes) -> bytes:
    """The small image as a lossless WebP whose `EXIF` chunk holds `payload`."""
    data = save(small_image(), "WEBP", lossless=True, exif=exif(6))
    out, at = b"", 12
    while at < len(data):
        kind = data[at : at + 4]
        (length,) = struct.unpack("<I", data[at + 4 : at + 8])
        body = data[at + 8 : at + 8 + length]
        if kind == b"EXIF":
            body = payload
        out += kind + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)
        at += 8 + length + length % 2
    return b"RIFF" + struct.pack("<I", 4 + len(out)) + b"WEBP" + out


def jpeg_with_app1(payloads: list[bytes]) -> bytes:
    """The gradient as a JPEG with these APP1 segments after its JFIF header."""
    data = save(gradient_image(), "JPEG", quality=90)
    assert data[2:4] == b"\xff\xe0"
    (length,) = struct.unpack(">H", data[4:6])
    head, tail = data[: 4 + length], data[4 + length :]
    segments = b"".join(
        b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
        for payload in payloads
    )
    return head + segments + tail


def jpeg_exif(orientation: int) -> bytes:
    return b"Exif\0\0" + tiff_block(orientation)


# name, where the orientation is, file, the orientation each set reads.
CASES = [
    (
        "jpeg_exif_6",
        "JPEG, one EXIF segment, orientation 6",
        jpeg_with_app1([jpeg_exif(6)]),
        {"vllm_rs": 6, "pillow": 6},
    ),
    (
        "png_exif_before_pixels_6",
        "PNG, eXIf chunk before the pixel data, orientation 6",
        png_with(before_idat=[(b"eXIf", tiff_block(6))]),
        {"vllm_rs": 6, "pillow": 6},
    ),
    (
        "png_exif_after_pixels_6",
        "PNG, eXIf chunk after the pixel data, orientation 6",
        png_with(after_idat=[(b"eXIf", tiff_block(6))]),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "png_exif_3_before_pixels_6_after",
        "PNG, eXIf chunk with orientation 3 before the pixel data and one with "
        "orientation 6 after it",
        png_with(
            before_idat=[(b"eXIf", tiff_block(3))],
            after_idat=[(b"eXIf", tiff_block(6))],
        ),
        {"vllm_rs": 3, "pillow": 6},
    ),
    (
        "png_raw_profile_exif_6",
        "PNG, tEXt chunk 'Raw profile type exif', no eXIf chunk, orientation 6",
        png_with(before_idat=[(b"tEXt", raw_profile(jpeg_exif(6)))]),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "png_exif_with_jpeg_prefix_6",
        "PNG, eXIf chunk whose block starts with the 'Exif\\0\\0' of a JPEG "
        "segment, orientation 6",
        png_with(before_idat=[(b"eXIf", jpeg_exif(6))]),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "webp_exif_with_jpeg_prefix_6",
        "WebP, EXIF chunk whose block starts with the 'Exif\\0\\0' of a JPEG "
        "segment, orientation 6",
        webp_with_exif(jpeg_exif(6)),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "jpeg_exif_3_then_6",
        "JPEG, two EXIF segments, orientation 3 then 6",
        jpeg_with_app1([jpeg_exif(3), jpeg_exif(6)]),
        {"vllm_rs": 6, "pillow": 3},
    ),
    (
        "jpeg_exif_6_then_3",
        "JPEG, two EXIF segments, orientation 6 then 3",
        jpeg_with_app1([jpeg_exif(6), jpeg_exif(3)]),
        {"vllm_rs": 3, "pillow": 6},
    ),
    (
        "xmp_jpeg_6",
        "JPEG, tiff:Orientation 6 in an XMP packet, no EXIF",
        save(gradient_image(), "JPEG", quality=90, xmp=xmp(6)),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "xmp_png_6",
        "PNG, tiff:Orientation 6 in an XMP packet (iTXt), no EXIF",
        save(small_image(), "PNG", pnginfo=png_xmp(6)),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "xmp_webp_6",
        "WebP, tiff:Orientation 6 in an XMP packet, no EXIF",
        save(small_image(), "WEBP", lossless=True, xmp=xmp(6)),
        {"vllm_rs": 1, "pillow": 6},
    ),
    (
        "xmp_png_compressed_6",
        "PNG, tiff:Orientation 6 in a compressed XMP packet (iTXt with its "
        "compression flag), no EXIF",
        save(small_image(), "PNG", pnginfo=png_xmp(6, compressed=True)),
        {"vllm_rs": 1, "pillow": None},
    ),
]


def rgb(image: Image.Image) -> dict:
    image = image.convert("RGB")
    return {
        "width": image.width,
        "height": image.height,
        "rgb": base64.b64encode(image.tobytes()).decode(),
    }


def vllm_loader():
    try:
        import vllm
        from vllm.multimodal.media.image import ImageMediaIO
    except ImportError:
        return None, None
    return vllm.__version__, ImageMediaIO(image_mode="RGB")


def main() -> None:
    vllm_version, vllm_io = vllm_loader()
    cases = []
    for name, where, data, orientations in CASES:
        stored = Image.open(BytesIO(data))
        stored.load()
        shown = rgb(ImageOps.exif_transpose(Image.open(BytesIO(data))))
        if vllm_io is not None:
            loaded = vllm_io.load_bytes(data)
            assert rgb(getattr(loaded, "media", loaded)) == shown, name
        sets = {}
        for sources, orientation in orientations.items():
            if orientation is None:
                # The set refuses the file. Pillow must turn it, or the case
                # shows nothing.
                assert shown != rgb(stored), name
                sets[sources] = None
                continue
            turn = TRANSPOSE.get(orientation)
            image = stored if turn is None else stored.transpose(turn)
            sets[sources] = {"orientation": orientation, **rgb(image)}
        if sets["pillow"] is not None:
            assert {key: sets["pillow"][key] for key in shown} == shown, name
        cases.append(
            {
                "name": name,
                "where": where,
                "file": base64.b64encode(data).decode(),
                "pillow": shown,
                "sets": sets,
            }
        )
    fixture = {
        "written_with": {"pillow": PIL.__version__, "vllm": vllm_version},
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(
        f"{OUTPUT.name}: {len(cases)} cases, Pillow {PIL.__version__}, vLLM {vllm_version}"
    )


if __name__ == "__main__":
    main()
