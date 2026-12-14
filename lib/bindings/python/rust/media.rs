// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline (`data:`) media helpers that work on a Python `str` in place.
//!
//! In CPython, slicing or encoding a multi-megabyte `str` copies it while holding
//! the GIL, and `binascii.a2b_base64` holds the GIL for the whole decode. A burst
//! of inline images then stalls every other Python thread, including the worker's
//! event loop. These functions borrow the `str` buffer and release the GIL.

use base64::engine::{GeneralPurpose, GeneralPurposeConfig};
use base64::{DecodeSliceError, Engine as _, alphabet};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sha2::{Digest, Sha256};

/// The standard alphabet with required padding. Non-zero trailing bits pass, as
/// they do in `base64.b64decode(s, validate=True)`.
const STRICT: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
);

/// Smaller inputs finish sooner than a GIL handoff, so they keep the GIL.
/// CPython's `hashlib` uses the same bound.
const GIL_RELEASE_MIN_BYTES: usize = 2048;

fn without_gil_if_large<T: Send>(
    py: Python<'_>,
    input_len: usize,
    work: impl FnOnce() -> T + Send,
) -> T {
    if input_len < GIL_RELEASE_MIN_BYTES {
        work()
    } else {
        py.detach(work)
    }
}

/// The bytes of `data[start:]`. `start` counts characters, as a Python index does.
fn tail(data: &str, start: usize) -> Option<&[u8]> {
    let offset = data
        .char_indices()
        .map(|(offset, _)| offset)
        .chain(std::iter::once(data.len()))
        .nth(start)?;
    Some(&data.as_bytes()[offset..])
}

/// The part of `encoded` to decode and its exact decoded size, or `None` if the
/// length and padding rule the input out.
///
/// Padding after a complete quartet is dropped. CPython accepted it in strict
/// mode until 3.12.4, so requests that carry it must keep working.
fn split_padding(encoded: &[u8]) -> Option<(&[u8], usize)> {
    let padding = encoded.iter().rev().take_while(|&&b| b == b'=').count();
    let symbols = encoded.len() - padding;
    let whole = symbols / 4 * 3;
    match (symbols % 4, padding) {
        (0, 0) => Some((encoded, whole)),
        (0, _) if symbols > 0 => Some((&encoded[..symbols], whole)),
        (2, 2) => Some((encoded, whole + 1)),
        (3, 1) => Some((encoded, whole + 2)),
        _ => None,
    }
}

fn decode_into(encoded: &[u8], out: &mut [u8]) -> Result<(), String> {
    match STRICT.decode_slice(encoded, out) {
        Ok(written) if written == out.len() => Ok(()),
        Err(DecodeSliceError::DecodeError(error)) => Err(error.to_string()),
        // `out` has the exact decoded size, so neither of these can happen.
        Ok(_) | Err(DecodeSliceError::OutputSliceTooSmall) => Err("Invalid padding".to_string()),
    }
}

/// Strictly decode standard padded base64 from `data[start:]`.
///
/// Accepts what `base64.b64decode(s, validate=True)` accepts, including padding
/// after a complete quartet, which CPython stopped accepting in 3.12.4. Raises
/// `ValueError` for anything else. An ASCII `data` is read in place and decoded
/// with the GIL released; only allocating the result holds it.
#[pyfunction]
#[pyo3(signature = (data, start=0))]
pub(crate) fn b64decode<'py>(
    py: Python<'py>,
    data: &str,
    start: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let encoded =
        tail(data, start).ok_or_else(|| PyValueError::new_err("start is past the end of data"))?;
    let (encoded, len) =
        split_padding(encoded).ok_or_else(|| PyValueError::new_err("Incorrect padding"))?;
    PyBytes::new_with(py, len, |out| {
        without_gil_if_large(py, encoded.len(), || decode_into(encoded, out))
            .map_err(PyValueError::new_err)
    })
}

/// Lowercase hex SHA-256 of the UTF-8 bytes of `data`, the value of
/// `hashlib.sha256(data.encode()).hexdigest()`.
///
/// An ASCII `data` is hashed in place, with the GIL released.
#[pyfunction]
pub(crate) fn sha256_hex(py: Python<'_>, data: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    without_gil_if_large(py, data.len(), || {
        let mut hex = String::with_capacity(64);
        for byte in Sha256::digest(data.as_bytes()) {
            hex.push(HEX[usize::from(byte >> 4)] as char);
            hex.push(HEX[usize::from(byte & 0xf)] as char);
        }
        hex
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(encoded: &str) -> Result<Vec<u8>, String> {
        let (encoded, len) = split_padding(encoded.as_bytes()).ok_or("Incorrect padding")?;
        let mut out = vec![0; len];
        decode_into(encoded, &mut out).map(|()| out)
    }

    // What CPython 3.11 accepts in strict mode: required padding, non-zero bits
    // after the last full byte, and any padding after a complete quartet.
    #[test]
    fn accepts_what_cpython_strict_mode_accepts() {
        assert_eq!(decode("").unwrap(), b"");
        assert_eq!(decode("QQ==").unwrap(), b"A");
        assert_eq!(decode("QUI=").unwrap(), b"AB");
        assert_eq!(decode("QUJ=").unwrap(), b"AB");
        assert_eq!(decode("QUJD").unwrap(), b"ABC");
        assert_eq!(decode("QUJD=").unwrap(), b"ABC");
        assert_eq!(decode("QUJD====").unwrap(), b"ABC");
    }

    #[test]
    fn rejects_what_cpython_strict_mode_rejects() {
        for malformed in [
            "QUI", "QQ=", "QQ===", "QUI==", "====", "Q=Q=", "QQ==QUJD", "QU\nD", "QUJD-_==",
        ] {
            assert!(decode(malformed).is_err(), "accepted {malformed:?}");
        }
    }

    #[test]
    fn tail_starts_at_a_character_index() {
        assert_eq!(tail("data:,QUJD", 6), Some(b"QUJD".as_slice()));
        assert_eq!(tail("QUJD", 4), Some(b"".as_slice()));
        assert_eq!(tail("QUJD", 5), None);
        // "é" is one character and two bytes.
        assert_eq!(tail("é,QUJD", 2), Some(b"QUJD".as_slice()));
    }
}
