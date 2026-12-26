// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, ErrorKind, Read};
use std::path::{Component, Path, PathBuf};

use prost::{Message, encoding::decode_varint};

#[derive(Debug, thiserror::Error)]
#[error("ONNX message exceeds its parent bounds")]
struct MessageBoundsOverrun;

fn is_bounds_overrun(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|error| error.is::<MessageBoundsOverrun>())
}

const MAX_MESSAGE_DEPTH: usize = 100;
const MAX_EXTERNAL_ENTRY_BYTES: u64 = 64 * 1024;

pub(super) fn external_data_complete(path: &Path) -> io::Result<bool> {
    external_data_complete_at(path, None)
}

pub(super) fn external_data_complete_at(
    path: &Path,
    exchange: Option<(&Path, &Path)>,
) -> io::Result<bool> {
    match check_file(path, None, exchange) {
        Err(error) if is_bounds_overrun(&error) => Ok(false),
        result => result.map(|complete| complete == Some(true)),
    }
}

pub(super) fn shared_external_data_complete(
    path: &Path,
    sidecars: &mut HashSet<PathBuf>,
    has_bounds_error: &mut bool,
) -> io::Result<Option<bool>> {
    shared_external_data_complete_at(path, sidecars, has_bounds_error, None)
}

pub(super) fn shared_external_data_complete_at(
    path: &Path,
    sidecars: &mut HashSet<PathBuf>,
    has_bounds_error: &mut bool,
    exchange: Option<(&Path, &Path)>,
) -> io::Result<Option<bool>> {
    let mut references = Sidecars {
        required: sidecars,
        provisional: HashSet::new(),
        retry_denied: false,
    };
    let result = check_file(path, Some(&mut references), exchange);
    if !matches!(result, Ok(Some(_))) {
        // A partial scan or merged descriptor cannot establish the final location.
        references.required.extend(references.provisional);
    }
    match result {
        Err(error) if is_bounds_overrun(&error) => {
            *has_bounds_error = true;
            Ok(Some(false))
        }
        result => result,
    }
}

// Retry only to prove incompleteness. A successful retry cannot establish readability.
pub(super) fn incomplete_sidecars(path: &Path) -> Option<HashSet<PathBuf>> {
    let mut paths = HashSet::new();
    let mut sidecars = Sidecars {
        required: &mut paths,
        provisional: HashSet::new(),
        retry_denied: true,
    };
    matches!(check_file(path, Some(&mut sidecars), None), Ok(Some(false))).then_some(paths)
}

struct Sidecars<'a> {
    retry_denied: bool,
    required: &'a mut HashSet<PathBuf>,
    provisional: HashSet<PathBuf>,
}

fn check_file(
    path: &Path,
    sidecars: Option<&mut Sidecars<'_>>,
    exchange: Option<(&Path, &Path)>,
) -> io::Result<Option<bool>> {
    let file = super::resolve_staged(path.to_owned(), exchange)?;
    if sidecars.is_some() {
        match file.metadata() {
            Ok(metadata) if metadata.is_dir() => return Ok(None),
            Ok(metadata) if !metadata.is_file() => return Ok(Some(false)),
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Some(false)),
            Err(error) => return Err(error),
            Ok(_) => {}
        }
    }
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK);
    }
    // External locations are relative to the logical graph, even when the graph is a link.
    let file = match options.open(file) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Some(false)),
        Err(error) => return Err(error),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Ok((!metadata.is_dir()).then_some(false));
    }
    if metadata.len() == 0 {
        // Keep possible independent sidecars as for a truncated message.
        return Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun));
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut reader = BufReader::new(file);
    match check_message(
        &mut reader,
        dir,
        Kind::Model,
        metadata.len(),
        0,
        sidecars,
        exchange,
    ) {
        Ok(complete) => {
            if complete == Some(true) && reader.get_ref().metadata()?.len() != metadata.len() {
                return Ok(None);
            }
            Ok(complete)
        }
        Err(error) if is_bounds_overrun(&error) => Err(error),
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::InvalidData | ErrorKind::UnexpectedEof
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Model,
    Graph,
    ValueInfo,
    ValueType,
    OpaqueType,
    TensorType,
    SequenceType,
    MapType,
    Shape,
    Dimension,
    Node,
    Attribute,
    Tensor { may_merge: bool },
    SparseTensor,
    Function,
    OpsetImport,
    TrainingInfo,
    Annotation,
    NodeDevice,
    Sharding,
    ShardedDim,
    DeviceGroup,
    Leaf,
}

impl Kind {
    // Embedded messages checked by the cache scanner (onnx/onnx.proto3).
    fn child(self, field: u64) -> Option<Self> {
        use Kind::*;
        match (self, field) {
            (Model, 7) | (Attribute, 6 | 11) | (TrainingInfo, 1 | 2) => Some(Graph),
            (Model, 8) | (Function, 9) => Some(OpsetImport),
            (Model, 20) => Some(TrainingInfo),
            (Model, 25) => Some(Function),
            (Graph, 1) | (Function, 7) => Some(Node),
            (Graph, 11..=13) | (Function, 12) => Some(ValueInfo),
            (ValueInfo | MapType, 2) | (SequenceType, 1) | (Attribute, 14 | 15) => Some(ValueType),
            (ValueType, 7) => Some(OpaqueType),
            (ValueType, 1 | 8) => Some(TensorType), // Tensor and sparse tensor.
            (ValueType, 4 | 9) => Some(SequenceType), // Sequence and optional.
            (ValueType, 5) => Some(MapType),
            (TensorType, 2) => Some(Shape),
            (Shape, 1) => Some(Dimension),
            (Graph, 5) | (Attribute, 10) => Some(Tensor { may_merge: false }),
            (Attribute, 5) | (SparseTensor, 1 | 2) => Some(Tensor { may_merge: true }),
            (Graph, 15) | (Attribute, 22 | 23) => Some(SparseTensor),
            (Node, 5) | (Function, 11) => Some(Attribute),
            (Graph, 14) => Some(Annotation),
            (Node, 10) => Some(NodeDevice),
            (NodeDevice, 2) => Some(Sharding),
            (Sharding, 4) => Some(ShardedDim),
            (Sharding, 3) => Some(DeviceGroup),
            (Model | Function, 14)
            | (Graph | Tensor { .. }, 16)
            | (Node, 9)
            | (ValueInfo, 4)
            | (Annotation | ShardedDim, 2)
            | (TrainingInfo, 3 | 4)
            | (Model, 26) => Some(Leaf),
            _ => None,
        }
    }
}

fn check_message(
    reader: &mut BufReader<File>,
    dir: &Path,
    kind: Kind,
    mut remaining: u64,
    depth: usize,
    mut sidecars: Option<&mut Sidecars<'_>>,
    exchange: Option<(&Path, &Path)>,
) -> io::Result<Option<bool>> {
    if depth >= MAX_MESSAGE_DEPTH {
        return Err(invalid_data());
    }
    let mut ir_version = 0;
    let mut graph = false;
    let mut data_location = 0;
    let mut elements = Some(1);
    let mut data_type = 0;
    let mut segment = None;
    let mut external = ExternalData::default();
    let mut duplicate_location = false;
    let mut complete = Some(true);
    let mut singular_fields = HashSet::new();
    while remaining > 0 {
        let key = read_varint(reader, &mut remaining)?;
        let field = key >> 3;
        if field == 0 || field > u64::from(prost::encoding::MAX_TAG) {
            return Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun));
        }
        let wire = key & 7;
        let bytes = match wire {
            0 => {
                let value = read_varint(reader, &mut remaining)?;
                match (kind, field) {
                    (Kind::Model, 1) => ir_version = value,
                    (Kind::Tensor { .. }, 1) | (Kind::SparseTensor, 3) => {
                        add_dimension(&mut elements, value)?
                    }
                    (Kind::Tensor { .. }, 2) => data_type = value as i32,
                    (Kind::Tensor { .. }, 14) => data_location = value as i32,
                    _ => {}
                }
                continue;
            }
            1 => 8,
            2 => read_varint(reader, &mut remaining)?,
            5 => 4,
            4 | 6 | 7 => return Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun)),
            _ => return Err(invalid_data()),
        };
        let partial_value = match (kind, field, wire) {
            (Kind::Tensor { .. }, 4, 2) | (Kind::Attribute, 7, 2) => !bytes.is_multiple_of(4),
            (Kind::Tensor { .. }, 10, 2) => !bytes.is_multiple_of(8), // double_data
            _ => false,
        };
        if bytes > remaining || partial_value {
            if depth == 0 && wire == 2 {
                if let Some(references) = sidecars {
                    references.required.extend(references.provisional.drain());
                }
                return Ok(Some(false));
            }
            return Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun));
        }
        remaining = remaining.checked_sub(bytes).ok_or_else(invalid_data)?;

        if wire == 2
            && bytes != 0
            && sidecars.is_some()
            && matches!(
                (kind, field),
                (Kind::Model, 7)
                    | (Kind::TrainingInfo, 1 | 2)
                    | (Kind::Attribute, 5 | 6 | 22)
                    | (Kind::SparseTensor, 1 | 2)
            )
            && !singular_fields.insert(field)
        {
            complete = None;
        }
        if wire == 2
            && let Some(child) = kind.child(field)
        {
            let child_complete = check_message(
                reader,
                dir,
                child,
                bytes,
                depth + 1,
                sidecars.as_deref_mut(),
                exchange,
            )?;
            if child_complete != Some(true) && sidecars.is_none() {
                return Ok(child_complete);
            }
            complete = complete
                .zip(child_complete)
                .map(|(left, right)| left && right);
            graph |= child == Kind::Graph && bytes != 0;
        } else if wire == 2
            && matches!(
                (kind, field),
                (Kind::Tensor { .. }, 1) | (Kind::SparseTensor, 3)
            )
        {
            let mut dimensions = bytes;
            while dimensions > 0 {
                add_dimension(&mut elements, read_varint(reader, &mut dimensions)?)?;
            }
        } else if wire == 2 && matches!(kind, Kind::Tensor { .. }) && matches!(field, 3 | 13) {
            if bytes > MAX_EXTERNAL_ENTRY_BYTES {
                return Err(invalid_data());
            }
            let mut data = vec![0; bytes as usize];
            reader.read_exact(&mut data)?;
            if field == 3 {
                if segment
                    .get_or_insert_with(TensorSegment::default)
                    .merge(data.as_slice())
                    .is_err()
                {
                    // Distinguish truncated wire data from a bounded but unsupported segment.
                    reader.seek_relative(-(bytes as i64))?;
                    check_message(reader, dir, Kind::Leaf, bytes, depth + 1, None, None)?;
                    return Err(invalid_data());
                }
            } else {
                let entry = ExternalEntry::decode(data.as_slice()).map_err(|_| invalid_data())?;
                if entry.key == "location"
                    && external.location.is_some()
                    && sidecars.is_some()
                    && exchange.is_none()
                    && external.missing(dir)
                {
                    duplicate_location = true;
                    external.location = None;
                }
                external.record(entry)?;
            }
        } else if wire == 2
            && matches!(
                (kind, field),
                (Kind::Tensor { .. }, 5 | 7 | 11)
                    | (Kind::Attribute, 8)
                    | (Kind::Sharding | Kind::DeviceGroup, 2)
            )
            && bytes > 0
        {
            // A packed integer must terminate within its own record.
            reader.seek_relative(i64::try_from(bytes - 1).map_err(|_| invalid_data())?)?;
            read_varint(reader, &mut 1)?;
        } else {
            // Only inspect graph structure and external references. Inline tensor payloads
            // can be very large and need not be read to check the cache.
            reader.seek_relative(i64::try_from(bytes).map_err(|_| invalid_data())?)?;
        }
    }
    // Duplicate locations remain unsupported unless every candidate is missing.
    if duplicate_location && (data_location != 1 || !external.missing(dir)) {
        return Err(invalid_data());
    }
    if matches!(kind, Kind::Tensor { .. })
        && let Some(sidecars) = sidecars.as_deref_mut()
    {
        match external.path(dir) {
            Some(path) if data_location == 0 => {
                if matches!(kind, Kind::Tensor { may_merge: true }) {
                    sidecars.provisional.insert(path);
                }
            }
            Some(path) => {
                sidecars.required.insert(path);
            }
            None if data_location == 1 && external.location.is_some() => complete = None,
            None => {}
        }
    }
    let local = match kind {
        Kind::Model => (ir_version > 0 && graph).then_some(true),
        Kind::Tensor { .. } if data_location == 1 => {
            match minimum_tensor_bytes(data_type, elements, segment) {
                Some(bytes) => match external.complete(dir, bytes, exchange) {
                    Err(error)
                        if error.kind() == ErrorKind::PermissionDenied
                            && sidecars.is_some_and(|refs| refs.retry_denied) =>
                    {
                        Some(true)
                    }
                    result => Some(result?),
                },
                None => None,
            }
        }
        Kind::Tensor { .. } => (data_location == 0).then_some(true),
        _ => Some(true),
    };
    let complete = complete.zip(local).map(|(left, right)| left && right);
    // Keep an existing incomplete result so known-short sidecars stay rejected.
    if kind == Kind::Model && (ir_version as i64) < 0 && complete != Some(false) {
        return Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun));
    }
    Ok(complete)
}

fn add_dimension(elements: &mut Option<u128>, dimension: u64) -> io::Result<()> {
    let dimension = i64::try_from(dimension)
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun))?;
    *elements = if dimension == 0 {
        Some(0)
    } else {
        elements.and_then(|count| count.checked_mul(dimension as u128))
    };
    Ok(())
}

#[derive(Message)]
struct TensorSegment {
    #[prost(int64, tag = "1")]
    begin: i64,
    #[prost(int64, tag = "2")]
    end: i64,
}

fn minimum_tensor_bytes(
    data_type: i32,
    elements: Option<u128>,
    segment: Option<TensorSegment>,
) -> Option<u64> {
    let elements = elements?;
    let elements = match segment {
        Some(TensorSegment { begin, end })
            if begin >= 0 && end >= begin && end as u128 <= elements =>
        {
            (end - begin) as u128
        }
        Some(_) => return None,
        None => elements,
    };
    // TensorProto.DataType widths for external/raw data in the ONNX schema.
    let bits = match data_type {
        25 | 26 => 2,
        21..=23 => 4,
        27 | 28 => 6,
        2 | 3 | 9 | 17..=20 | 24 => 8,
        4 | 5 | 10 | 16 => 16,
        1 | 6 | 12 => 32,
        7 | 11 | 13 | 14 => 64,
        15 => 128,
        _ => return None,
    };
    u64::try_from(elements.checked_mul(bits)?.div_ceil(8)).ok()
}

fn read_varint(reader: &mut BufReader<File>, remaining: &mut u64) -> io::Result<u64> {
    let mut bytes = [0; 10];
    for index in 0..bytes.len() {
        *remaining = remaining
            .checked_sub(1)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun))?;
        reader.read_exact(&mut bytes[index..=index])?;
        if bytes[index] < 128 {
            return decode_varint(&mut &bytes[..=index])
                .map_err(|_| io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun));
        }
    }
    Err(io::Error::new(ErrorKind::InvalidData, MessageBoundsOverrun))
}

fn invalid_data() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, "Invalid ONNX model protobuf")
}

#[derive(Message)]
struct ExternalEntry {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Default)]
struct ExternalData {
    location: Option<String>,
    offset: Option<u64>,
    length: Option<u64>,
}

impl ExternalData {
    fn record(&mut self, entry: ExternalEntry) -> io::Result<()> {
        let duplicate = match entry.key.as_str() {
            "location" => self.location.replace(entry.value).is_some(),
            "offset" => self
                .offset
                .replace(entry.value.parse().map_err(|_| invalid_data())?)
                .is_some(),
            "length" => self
                .length
                .replace(entry.value.parse().map_err(|_| invalid_data())?)
                .is_some(),
            _ => false,
        };
        if duplicate {
            return Err(invalid_data());
        }
        Ok(())
    }

    fn path(&self, dir: &Path) -> Option<PathBuf> {
        let location = self.location.as_deref()?;
        let path = Path::new(location);
        (!location.is_empty()
            && path
                .components()
                .all(|part| matches!(part, Component::Normal(_) | Component::CurDir)))
        .then(|| dir.join(path))
    }

    fn missing(&self, dir: &Path) -> bool {
        self.path(dir).is_some_and(
            |path| matches!(path.symlink_metadata(), Err(e) if e.kind() == ErrorKind::NotFound),
        )
    }

    fn complete(
        &self,
        dir: &Path,
        required_bytes: u64,
        exchange: Option<(&Path, &Path)>,
    ) -> io::Result<bool> {
        let Some(path) = self.path(dir) else {
            return Ok(false);
        };
        let offset = self.offset.unwrap_or(0);
        let path = match super::resolve_staged(path, exchange) {
            // Keep link loops distinct from unsupported protobuf encodings.
            Err(error) if error.kind() == ErrorKind::InvalidData => return Ok(false),
            path => path?,
        };
        Ok(super::readable_file_len(&path)?
            .and_then(|len| len.checked_sub(offset))
            .is_some_and(|available| {
                self.length
                    .is_none_or(|length| length == 0 || length == required_bytes)
                    && required_bytes <= available
            }))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::hub::stream_model_ready;
    use prost::encoding::{WireType, encode_key, encode_varint};

    fn integer(field: u32, value: u64, body: &mut Vec<u8>) {
        encode_key(field, WireType::Varint, body);
        encode_varint(value, body);
    }

    fn message(field: u32, bytes: &[u8], body: &mut Vec<u8>) {
        encode_key(field, WireType::LengthDelimited, body);
        encode_varint(bytes.len() as u64, body);
        body.extend_from_slice(bytes);
    }

    fn tensor(dim: Option<u8>, external: Option<(&str, &str, Option<&str>)>) -> Vec<u8> {
        let mut body = Vec::new();
        if let Some(dim) = dim {
            message(1, &[dim], &mut body); // packed dims
        }
        integer(2, 1, &mut body); // FLOAT
        message(8, b"weights", &mut body);
        if let Some((location, offset, length)) = external {
            let fields = [
                ("location", Some(location)),
                ("offset", Some(offset)),
                ("length", length),
            ];
            for (key, value) in fields {
                if let Some(value) = value {
                    let entry = ExternalEntry {
                        key: key.into(),
                        value: value.into(),
                    };
                    message(13, &entry.encode_to_vec(), &mut body);
                }
            }
            integer(14, 1, &mut body); // EXTERNAL
        } else {
            message(9, &1_f32.to_le_bytes(), &mut body);
        }
        body
    }

    fn save_model(dir: &Path, graph: &[u8]) -> io::Result<()> {
        let mut model = Vec::new();
        integer(1, 8, &mut model); // ir_version
        message(7, graph, &mut model);
        message(8, &[0x10, 13], &mut model); // default domain, opset 13
        fs::write(dir.join("model.onnx"), model)?;
        fs::write(dir.join("config.json"), b"{}")?;
        fs::write(dir.join("tokenizer.json"), b"{}")?;
        Ok(())
    }

    fn graph_with_output(output_name: &[u8], dim: Option<u8>) -> Vec<u8> {
        let mut graph = Vec::new();
        message(2, b"example", &mut graph);
        let mut output = Vec::new();
        message(1, output_name, &mut output);
        let mut tensor_type = vec![8, 1]; // FLOAT
        let shape = dim.map(|dim| [0x0a, 2, 8, dim]);
        message(
            2,
            shape.as_ref().map_or(&[], |bytes| bytes.as_slice()),
            &mut tensor_type,
        );
        let mut value_type = Vec::new();
        message(1, &tensor_type, &mut value_type);
        message(2, &value_type, &mut output);
        message(12, &output, &mut graph);
        graph
    }

    fn output_graph(initializer: &[u8], dim: Option<u8>) -> Vec<u8> {
        let mut graph = graph_with_output(b"weights", dim);
        message(5, initializer, &mut graph);
        graph
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn onnx_named_pipes_do_not_block() -> anyhow::Result<()> {
        use std::{
            process::Command,
            time::{Duration, Instant},
        };
        const CHILD: &str = "DYNAMO_TEST_ONNX_PIPE_CHILD";
        if let Some(marker) = std::env::var_os(CHILD) {
            let marker = PathBuf::from(marker);
            let temp =
                tempfile::tempdir_in(marker.parent().expect("parent-owned marker directory"))?;
            let fifo = temp.path().join("pipe.onnx");
            rustix::fs::mknodat(
                rustix::fs::CWD,
                &fifo,
                rustix::fs::FileType::Fifo,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                0,
            )?;
            let link = temp.path().join("link.onnx");
            std::os::unix::fs::symlink(&fifo, &link)?;
            for path in [&fifo, &link] {
                assert!(!external_data_complete(path)?);
                assert_eq!(
                    shared_external_data_complete(path, &mut HashSet::new(), &mut false)?,
                    Some(false)
                );
            }
            let export = temp.path().join("export");
            fs::create_dir(&export)?;
            let directory_link = temp.path().join("export.onnx");
            std::os::unix::fs::symlink(&export, &directory_link)?;
            assert_eq!(
                shared_external_data_complete(&directory_link, &mut HashSet::new(), &mut false)?,
                None
            );
            save_model(
                temp.path(),
                &output_graph(&tensor(Some(1), Some(("weights.bin", "0", None))), Some(1)),
            )?;
            fs::write(temp.path().join("weights.bin"), [0; 4])?;
            fs::remove_file(&link)?;
            std::os::unix::fs::symlink("model.onnx", &link)?;
            assert!(external_data_complete(&link)?);
            fs::write(marker, b"complete")?;
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let marker = temp.path().join("complete");
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--exact", "hub::onnx::tests::onnx_named_pipes_do_not_block"])
            .env(CHILD, &marker)
            .spawn()?;
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::ensure!(status.success(), "ONNX FIFO child failed");
                anyhow::ensure!(
                    marker.is_file(),
                    "ONNX FIFO child did not execute its assertions"
                );
                break;
            }
            if start.elapsed() > Duration::from_secs(5) {
                child.kill()?;
                child.wait()?;
                anyhow::bail!("ONNX FIFO probe blocked");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }

    #[test]
    fn onnx_dtype_uses_int32_wire_semantics() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        for (dtype, known) in [
            (1, true),
            ((1_u64 << 32) + 1, true),
            (99, false),
            (u64::MAX, false),
        ] {
            for (dim, size) in [(1, 3), (1, 4), (0, 0)] {
                let mut initializer = tensor(Some(dim), Some(("weights.bin", "0", None)));
                integer(2, dtype, &mut initializer);
                save_model(dir, &output_graph(&initializer, Some(dim)))?;
                fs::write(dir.join("weights.bin"), vec![0; size])?;
                let expected = known.then_some(dim == 0 || size == 4);
                let path = dir.join("model.onnx");
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    expected,
                    "dtype={dtype}, dim={dim}, size={size}"
                );
                assert_eq!(external_data_complete(&path)?, expected == Some(true));
            }
        }
        Ok(())
    }

    #[test]
    fn onnx_data_location_uses_enum_wire_semantics() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        for (location, known) in [(1, true), ((1_u64 << 32) + 1, true), (99, false)] {
            let mut initializer = tensor(Some(1), Some(("weights.bin", "0", None)));
            integer(14, location, &mut initializer);
            save_model(dir, &output_graph(&initializer, Some(1)))?;
            for size in [3, 4] {
                fs::write(dir.join("weights.bin"), vec![0; size])?;
                let expected = known.then_some(size == 4);
                let path = dir.join("model.onnx");
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    expected,
                    "location={location}, size={size}"
                );
                assert_eq!(external_data_complete(&path)?, expected == Some(true));
            }
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_duplicate_locations_require_definite_absence() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut data = tensor(Some(1), Some(("first.bin", "0", None)));
        let second = ExternalEntry {
            key: "location".into(),
            value: "second.bin".into(),
        };
        message(13, &second.encode_to_vec(), &mut data);
        save_model(dir, &output_graph(&data, Some(1)))?;
        assert_eq!(crate::hub::shared_offline_weights_ready(dir)?, Some(false));
        for name in ["first.bin", "second.bin", "legacy.weights"] {
            fs::write(dir.join(name), [0; 4])?;
            assert_eq!(crate::hub::shared_offline_weights_ready(dir)?, None);
            fs::remove_file(dir.join(name))?;
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_rejects_external_tensor_without_location() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let mut initializer = Vec::new();
        message(1, &[1], &mut initializer);
        integer(2, 1, &mut initializer);
        message(8, b"weights", &mut initializer);
        integer(14, 1, &mut initializer);
        save_model(temp.path(), &output_graph(&initializer, Some(1)))?;
        let path = temp.path().join("model.onnx");
        assert_eq!(
            shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
            Some(false)
        );
        assert!(!external_data_complete(&path)?);
        integer(2, 99, &mut initializer);
        save_model(temp.path(), &output_graph(&initializer, Some(1)))?;
        assert_eq!(
            shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
            None
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn shared_onnx_rejects_missing_blob_links() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        std::os::unix::fs::symlink("missing-blob", &path)?;
        assert_eq!(
            shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
            Some(false)
        );
        assert!(!external_data_complete(&path)?);
        Ok(())
    }

    #[test]
    fn shared_onnx_rejects_negative_dimensions() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        for packed in [false, true] {
            for dims in [
                &[u64::MAX][..],
                &[u64::MAX, 0][..],
                &[0, u64::MAX][..],
                &[0][..],
                &[1][..],
            ] {
                let mut initializer = Vec::new();
                integer(2, 1, &mut initializer);
                message(8, b"weights", &mut initializer);
                if packed {
                    let mut values = Vec::new();
                    for &dim in dims {
                        encode_varint(dim, &mut values);
                    }
                    message(1, &values, &mut initializer);
                } else {
                    for &dim in dims {
                        integer(1, dim, &mut initializer);
                    }
                }
                message(9, if dims == [0] { &[] } else { &[0; 4] }, &mut initializer);
                save_model(
                    temp.path(),
                    &output_graph(&initializer, Some(if dims == [0] { 0 } else { 1 })),
                )?;
                let invalid = dims.contains(&u64::MAX);
                let mut has_bounds_error = false;
                assert_eq!(
                    shared_external_data_complete(
                        &path,
                        &mut HashSet::new(),
                        &mut has_bounds_error
                    )?,
                    Some(!invalid),
                    "packed={packed}, dims={dims:?}"
                );
                assert_eq!(has_bounds_error, invalid);
                assert_eq!(external_data_complete(&path)?, !invalid);
            }
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_checks_truncated_varints_and_lengths() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let path = dir.join("model.onnx");
        // Unknown field 99 with fixed64 and fixed32 wire types.
        let fixed64: &[u8] = &[0x99, 0x06, 0, 0, 0, 0, 0, 0, 0, 0];
        let fixed32: &[u8] = &[0x9d, 0x06, 0, 0, 0, 0];
        let mut unterminated_value = vec![0x98, 0x06];
        unterminated_value.extend_from_slice(&[0x80; 10]);
        let mut unterminated_length = vec![0x9a, 0x06];
        unterminated_length.extend_from_slice(&[0x80; 10]);
        let mut overflow = vec![0x98, 0x06];
        overflow.extend_from_slice(&[0xff; 9]);
        overflow.push(2);
        let mut maximum = vec![0x98, 0x06];
        maximum.extend_from_slice(&[0xff; 9]);
        maximum.push(1);
        let mut noncanonical_zero = vec![0x98, 0x06];
        noncanonical_zero.extend_from_slice(&[0x80; 9]);
        noncanonical_zero.push(0);
        for (tail, complete, top_bounds_error) in [
            (&[0x80; 10][..], false, true),
            (unterminated_value.as_slice(), false, true),
            (unterminated_length.as_slice(), false, true),
            (overflow.as_slice(), false, true),
            (maximum.as_slice(), true, false),
            (noncanonical_zero.as_slice(), true, false),
            (&[0x80][..], false, true),                // Truncated key.
            (&[0x08, 0x80][..], false, true),          // Truncated value.
            (&[0x0a, 0x80][..], false, true),          // Truncated length.
            (&[0x0a, 1][..], false, false),            // Length exceeds the parent.
            (&[0x98, 0x06, 1][..], true, false),       // Unknown field 99.
            (&[0x98, 0x06, 0x81, 0][..], true, false), // Noncanonical valid varint.
            (&fixed64[..fixed64.len() - 1], false, true),
            (&fixed32[..fixed32.len() - 1], false, true),
            (fixed64, true, false),
            (fixed32, true, false),
        ] {
            for nested in [false, true] {
                let mut graph = output_graph(&tensor(Some(1), None), Some(1));
                if nested {
                    graph.extend_from_slice(tail);
                }
                save_model(dir, &graph)?;
                if !nested {
                    let mut model = fs::read(&path)?;
                    model.extend_from_slice(tail);
                    fs::write(&path, model)?;
                }
                let mut has_bounds_error = false;
                assert_eq!(
                    shared_external_data_complete(
                        &path,
                        &mut HashSet::new(),
                        &mut has_bounds_error,
                    )?,
                    Some(complete),
                    "nested={nested}, tail={tail:?}"
                );
                assert_eq!(has_bounds_error, !complete && (nested || top_bounds_error));
                assert_eq!(external_data_complete(&path)?, complete);
            }
        }
        Ok(())
    }

    #[test]
    fn onnx_checks_each_packed_tensor_record() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        for (field, width) in [(4, 4), (10, 8), (5, 2), (7, 2), (11, 2)] {
            let data = [0x80, 1, 0, 0, 0, 0, 0, 0];
            for split in [0, width - 1, width] {
                let mut initializer = Vec::new();
                message(field, &data[..split], &mut initializer);
                message(field, &data[split..width], &mut initializer);
                save_model(temp.path(), &output_graph(&initializer, Some(1)))?;
                let valid = split == 0 || split == width;
                assert_eq!(external_data_complete(&path)?, valid);
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    Some(valid)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn onnx_checks_packed_attributes() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        for (field, data, valid) in [
            (7, &[][..], true),
            (7, &[0; 3], false),
            (7, &[0; 4], true),
            (8, &[], true),
            (8, &[0x80], false),
            (8, &[0x80, 1], true),
        ] {
            let mut attribute = Vec::new();
            message(field, data, &mut attribute);
            let mut node = Vec::new();
            message(5, &attribute, &mut node);
            let mut graph = graph_with_output(b"result", Some(1));
            message(1, &node, &mut graph);
            save_model(temp.path(), &graph)?;
            assert_eq!(external_data_complete(&path)?, valid);
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                Some(valid)
            );
        }
        Ok(())
    }

    #[test]
    fn onnx_checks_graph_value_bounds() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        // ValueInfo and TensorAnnotation both have a name and an embedded field 2.
        for field in 11..=14 {
            for (value, valid) in [
                (&[0x0a, 1, b'x'][..], true),
                (&[0x0a, 4][..], false),                // Truncated name.
                (&[0x12, 2, 0x0a, 4][..], false),       // Truncated tensor type.
                (&[0x22, 2, 0x0a, 4][..], field == 14), // Only ValueInfo has metadata_props.
            ] {
                let mut graph = graph_with_output(b"result", Some(1));
                message(field, value, &mut graph);
                save_model(temp.path(), &graph)?;
                assert_eq!(external_data_complete(&path)?, valid);
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    Some(valid)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn onnx_checks_function_value_and_type_bounds() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        save_model(temp.path(), &graph_with_output(b"result", Some(1)))?;
        let model = fs::read(&path)?;
        for field in [12, 14, 15] {
            for (len, valid) in [(1, true), (4, false)] {
                let mut function = Vec::new();
                let name = [0x0a, len, b'x'];
                if field == 12 {
                    message(field, &name, &mut function);
                } else {
                    let mut ty = Vec::new();
                    message(7, &name, &mut ty); // opaque_type
                    let mut attr = Vec::new();
                    message(field, &ty, &mut attr);
                    message(11, &attr, &mut function);
                }
                let mut bytes = model.clone();
                message(25, &function, &mut bytes);
                fs::write(&path, bytes)?;
                assert_eq!(external_data_complete(&path)?, valid);
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    Some(valid)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn onnx_checks_opset_import_bounds() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        save_model(temp.path(), &output_graph(&tensor(Some(1), None), Some(1)))?;
        let model = fs::read(&path)?;
        for (import, valid) in [
            (&[0x0a, 1, b'x', 0x10, 1][..], true),
            (&[0x0a, 4][..], false),    // Truncated domain.
            (&[0x10, 0x80][..], false), // Truncated version.
        ] {
            for function in [false, true] {
                let mut bytes = model.clone();
                if function {
                    let mut body = Vec::new();
                    message(9, import, &mut body);
                    message(25, &body, &mut bytes);
                } else {
                    message(8, import, &mut bytes);
                }
                fs::write(&path, bytes)?;
                assert_eq!(external_data_complete(&path)?, valid);
                assert_eq!(
                    shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                    Some(valid)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_checks_signed_ir_version() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let path = dir.join("model.onnx");
        let write_model = |versions: &[i64], graph: &[u8]| {
            let mut model = Vec::new();
            message(7, graph, &mut model);
            for &version in versions {
                integer(1, version as u64, &mut model);
            }
            fs::write(&path, model)
        };
        let graph = output_graph(&tensor(Some(1), None), Some(1));
        for (versions, expected) in [
            (&[][..], None),
            (&[0][..], None),
            (&[-1][..], Some(false)),
            (&[i64::MIN][..], Some(false)),
            (&[-1, 8][..], Some(true)),
            (&[8, -1][..], Some(false)),
            (&[-1, 0][..], None),
            (&[i64::MAX][..], Some(true)),
        ] {
            write_model(versions, &graph)?;
            let mut has_bounds_error = false;
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut has_bounds_error)?,
                expected,
                "versions={versions:?}"
            );
            assert_eq!(has_bounds_error, expected == Some(false));
            assert_eq!(external_data_complete(&path)?, expected == Some(true));
        }

        let graph = output_graph(
            &tensor(Some(1), Some(("weights.bin", "0", Some("4")))),
            Some(1),
        );
        for bytes in [3, 4] {
            fs::write(dir.join("weights.bin"), vec![0; bytes])?;
            write_model(&[-1], &graph)?;
            let mut has_bounds_error = false;
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut has_bounds_error)?,
                Some(false)
            );
            assert_eq!(has_bounds_error, bytes == 4);
            assert!(!external_data_complete(&path)?);
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_rejects_nested_overruns_without_pruning_sidecars() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(dir.join("weights.bin"), [0; 4])?;
        let path = dir.join("model.onnx");
        let mut invalid_node = Vec::new();
        encode_key(5, WireType::LengthDelimited, &mut invalid_node);
        encode_varint(1, &mut invalid_node);

        for (nested, repeated_graph) in [(true, false), (true, true), (false, false)] {
            let mut graph = output_graph(
                &tensor(Some(1), Some(("weights.bin", "0", Some("4")))),
                Some(1),
            );
            if nested {
                message(1, &invalid_node, &mut graph);
            }
            save_model(dir, &graph)?;
            let mut model = Vec::new();
            if repeated_graph {
                message(7, &[], &mut model);
            }
            model.extend_from_slice(&fs::read(&path)?);
            if !nested {
                encode_key(7, WireType::LengthDelimited, &mut model);
                encode_varint(1, &mut model);
            }
            fs::write(&path, model)?;

            let existing = dir.join("existing.bin");
            let mut sidecars = HashSet::from([existing.clone()]);
            let mut has_bounds_error = false;
            assert_eq!(
                shared_external_data_complete(&path, &mut sidecars, &mut has_bounds_error)?,
                Some(false)
            );
            assert_eq!(sidecars, HashSet::from([existing, dir.join("weights.bin")]));
            assert_eq!(has_bounds_error, nested);
            assert!(!external_data_complete(&path)?);
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_distinguishes_reserved_wires_from_groups_and_unknown_fields()
    -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(dir.join("weights.bin"), [0; 4])?;
        for nested in [false, true] {
            for wire in 0..=7 {
                let mut tail = Vec::new();
                encode_varint((99 << 3) | wire, &mut tail);
                match wire {
                    0 => encode_varint(1, &mut tail),
                    1 => tail.extend_from_slice(&[0; 8]),
                    2 => encode_varint(0, &mut tail),
                    3 => encode_varint((99 << 3) | 4, &mut tail),
                    5 => tail.extend_from_slice(&[0; 4]),
                    _ => {}
                }
                let mut graph =
                    output_graph(&tensor(Some(1), Some(("weights.bin", "0", None))), Some(1));
                if nested {
                    graph.extend_from_slice(&tail);
                }
                save_model(dir, &graph)?;
                let path = dir.join("model.onnx");
                if !nested {
                    let mut model = fs::read(&path)?;
                    model.extend_from_slice(&tail);
                    fs::write(&path, model)?;
                }
                let mut references = HashSet::new();
                let mut partial = false;
                let expected = match wire {
                    3 => None,
                    4 | 6 | 7 => Some(false),
                    _ => Some(true),
                };
                assert_eq!(
                    shared_external_data_complete(&path, &mut references, &mut partial)?,
                    expected,
                    "nested={nested}, wire={wire}"
                );
                assert_eq!(partial, matches!(wire, 4 | 6 | 7));
                assert!(references.contains(&dir.join("weights.bin")));
                assert_eq!(external_data_complete(&path)?, expected == Some(true));
            }
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_rejects_illegal_fields_with_partial_reference_protection() -> anyhow::Result<()>
    {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(dir.join("weights.bin"), [0; 4])?;
        for nested in [false, true] {
            for field in [0, u64::from(prost::encoding::MAX_TAG) + 1] {
                let mut graph =
                    output_graph(&tensor(Some(1), Some(("weights.bin", "0", None))), Some(1));
                let mut invalid = Vec::new();
                encode_varint(field << 3, &mut invalid);
                encode_varint(0, &mut invalid);
                if nested {
                    graph.extend_from_slice(&invalid);
                }
                save_model(dir, &graph)?;
                let path = dir.join("model.onnx");
                if !nested {
                    let mut model = fs::read(&path)?;
                    model.extend_from_slice(&invalid);
                    fs::write(&path, model)?;
                }
                let mut references = HashSet::new();
                let mut partial = false;
                assert_eq!(
                    shared_external_data_complete(&path, &mut references, &mut partial)?,
                    Some(false)
                );
                assert!(partial);
                assert!(references.contains(&dir.join("weights.bin")));
                assert!(!external_data_complete(&path)?);
            }
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_checks_all_referenced_sidecars() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut graph = output_graph(
            &tensor(Some(1), Some(("./weights.bin", "0", Some("4")))),
            Some(1),
        );
        let mut second = tensor(Some(1), Some(("other.bin", "0", Some("4"))));
        message(8, b"other", &mut second);
        message(5, &second, &mut graph);
        save_model(dir, &graph)?;
        let path = dir.join("model.onnx");
        let mut sidecars = HashSet::new();
        assert_eq!(
            shared_external_data_complete(&path, &mut sidecars, &mut false)?,
            Some(false)
        );
        assert_eq!(
            sidecars,
            HashSet::from([dir.join("weights.bin"), dir.join("other.bin")])
        );
        fs::write(dir.join("weights.bin"), [0; 4])?;
        fs::write(dir.join("other.bin"), [0; 4])?;
        assert_eq!(
            shared_external_data_complete(&path, &mut sidecars, &mut false)?,
            Some(true)
        );
        fs::write(dir.join("weights.bin"), [0; 3])?;
        assert_eq!(
            shared_external_data_complete(&path, &mut sidecars, &mut false)?,
            Some(false)
        );
        Ok(())
    }

    #[test]
    fn shared_onnx_preserves_unknown_and_merged_messages() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let path = dir.join("model.onnx");
        let mut graph = output_graph(
            &tensor(Some(1), Some(("missing.bin", "0", Some("4")))),
            Some(1),
        );
        let mut unknown = tensor(Some(1), Some(("future.bin", "0", Some("4"))));
        integer(2, 99, &mut unknown);
        message(8, b"future", &mut unknown);
        message(5, &unknown, &mut graph);
        save_model(dir, &graph)?;
        assert!(!external_data_complete(&path)?);
        let mut sidecars = HashSet::new();
        assert_eq!(
            shared_external_data_complete(&path, &mut sidecars, &mut false)?,
            None
        );
        assert_eq!(
            sidecars,
            HashSet::from([dir.join("missing.bin"), dir.join("future.bin")])
        );

        fs::write(dir.join("weights.bin"), [0; 4])?;
        let initializer = tensor(Some(1), Some(("weights.bin", "0", Some("4"))));
        save_model(dir, &output_graph(&initializer, Some(1)))?;
        let model = fs::read(&path)?;
        for empty_first in [true, false] {
            let mut repeated_graph = Vec::new();
            if empty_first {
                message(7, &[], &mut repeated_graph);
            }
            repeated_graph.extend_from_slice(&model);
            if !empty_first {
                message(7, &[], &mut repeated_graph);
            }
            fs::write(&path, repeated_graph)?;
            assert!(external_data_complete(&path)?);
            assert_eq!(
                shared_external_data_complete(&path, &mut sidecars, &mut false)?,
                Some(true)
            );
        }

        let mut attribute = Vec::new();
        message(1, b"value", &mut attribute);
        integer(20, 4, &mut attribute);
        let mut descriptor = Vec::new();
        message(1, &[1], &mut descriptor);
        integer(2, 1, &mut descriptor);
        integer(14, 1, &mut descriptor);
        let mut data = Vec::new();
        message(
            13,
            &ExternalEntry {
                key: "location".into(),
                value: "weights.bin".into(),
            }
            .encode_to_vec(),
            &mut data,
        );
        message(5, &descriptor, &mut attribute);
        message(5, &data, &mut attribute);
        let mut node = Vec::new();
        message(2, b"weights", &mut node);
        message(4, b"Constant", &mut node);
        message(5, &attribute, &mut node);
        let mut graph = graph_with_output(b"weights", Some(1));
        message(1, &node, &mut graph);
        save_model(dir, &graph)?;
        assert!(!external_data_complete(&path)?);
        let mut sidecars = HashSet::new();
        assert_eq!(
            shared_external_data_complete(&path, &mut sidecars, &mut false)?,
            None
        );
        assert!(sidecars.contains(&dir.join("weights.bin")));
        Ok(())
    }

    #[test]
    fn shared_onnx_preserves_io_errors_and_strict_early_exit() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(dir.join("config.json"), b"file")?;
        let mut graph = output_graph(
            &tensor(Some(1), Some(("missing.bin", "0", Some("4")))),
            Some(1),
        );
        message(
            5,
            &tensor(Some(1), Some(("config.json/weights.bin", "0", Some("4")))),
            &mut graph,
        );
        save_model(dir, &graph)?;
        let path = dir.join("model.onnx");
        assert!(!external_data_complete(&path)?);
        assert_eq!(
            shared_external_data_complete(&path, &mut HashSet::new(), &mut false)
                .unwrap_err()
                .kind(),
            ErrorKind::NotADirectory
        );
        fs::write(dir.join("missing.bin"), [0; 4])?;
        assert_eq!(
            external_data_complete(&path).unwrap_err().kind(),
            ErrorKind::NotADirectory
        );
        assert_eq!(crate::hub::shared_offline_weights_ready(dir)?, Some(false));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn missing_initializer_survives_unreadable_sidecar() -> anyhow::Result<()> {
        use crate::hub::shared_offline_weights_ready;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("private.bin");
        fs::write(&path, [0; 4])?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000))?;
        if fs::File::open(&path).is_ok() {
            return Ok(()); // Privileged users can still read the file.
        }
        let private = tensor(Some(1), Some(("private.bin", "0", None)));
        let mut missing = tensor(Some(1), Some(("missing.bin", "0", None)));
        message(8, b"missing", &mut missing);
        save_model(dir.path(), &output_graph(&private, Some(1)))?;
        assert!(crate::hub::permission_denied(
            &shared_offline_weights_ready(dir.path()).unwrap_err()
        ));
        for (first, second) in [(&private, &missing), (&missing, &private)] {
            let mut graph = output_graph(first, Some(1));
            message(5, second, &mut graph);
            save_model(dir.path(), &graph)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        }
        Ok(())
    }

    #[test]
    fn onnx_requires_a_nonempty_graph_across_repeated_fields() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("model.onnx");
        let graph = output_graph(&tensor(Some(1), None), Some(1));
        let valid = graph.as_slice();
        for (first, second, expected) in [
            (&[][..], &[][..], false),
            (&[], valid, true),
            (valid, &[], true),
        ] {
            save_model(temp.path(), first)?;
            let mut model = fs::read(&path)?;
            message(7, second, &mut model);
            fs::write(&path, model)?;
            assert_eq!(external_data_complete(&path)?, expected);
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                expected.then_some(true)
            );
        }
        Ok(())
    }

    #[test]
    fn onnx_cache_requires_external_tensor_data() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        save_model(dir, &output_graph(&tensor(Some(1), None), Some(1)))?;
        assert!(stream_model_ready(dir, false)?);

        let mut inline = tensor(Some(1), None);
        message(
            13,
            &ExternalEntry {
                key: "location".into(),
                value: "missing.bin".into(),
            }
            .encode_to_vec(),
            &mut inline,
        );
        save_model(dir, &output_graph(&inline, Some(1)))?;
        assert!(
            stream_model_ready(dir, false)?,
            "inline tensor with stale location"
        );
        assert!(crate::hub::onnx_sidecars(&dir.join("model.onnx")).is_empty());

        save_model(
            dir,
            &output_graph(
                &tensor(Some(1), Some(("./weights.bin", "3", Some("4")))),
                Some(1),
            ),
        )?;
        assert!(stream_model_ready(dir, true)?);
        assert!(
            !stream_model_ready(dir, false)?,
            "missing external tensor data"
        );
        let data = dir.join("weights.bin");
        fs::write(&data, [0; 6])?;
        assert!(
            !stream_model_ready(dir, false)?,
            "truncated external tensor data"
        );
        fs::write(&data, [0; 7])?;
        assert!(stream_model_ready(dir, false)?);

        save_model(
            dir,
            &output_graph(
                &tensor(
                    Some(1),
                    Some(("weights.bin", "18446744073709551615", Some("4"))),
                ),
                Some(1),
            ),
        )?;
        assert!(!stream_model_ready(dir, false)?, "overflowing tensor range");
        Ok(())
    }

    #[test]
    fn onnx_cache_distinguishes_empty_tensor_from_missing_bytes() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let data = dir.join("weights.bin");
        fs::write(&data, [])?;
        for dim in [None, Some(0)] {
            let initializer = tensor(dim, Some(("weights.bin", "0", None)));
            save_model(dir, &output_graph(&initializer, dim))?;
            assert_eq!(stream_model_ready(dir, false)?, dim == Some(0));
        }
        for length in [None, Some("0")] {
            let initializer = tensor(None, Some(("weights.bin", "4", length)));
            save_model(dir, &output_graph(&initializer, None))?;
            fs::write(&data, [0; 3])?;
            assert!(!stream_model_ready(dir, false)?, "offset past EOF");
            fs::write(&data, [0; 4])?;
            assert!(!stream_model_ready(dir, false)?, "offset at EOF");
            fs::write(&data, [0; 7])?;
            assert!(
                !stream_model_ready(dir, false)?,
                "three bytes for a FLOAT scalar"
            );
            fs::write(&data, [0; 8])?;
            assert!(stream_model_ready(dir, false)?);
        }

        let initializer = tensor(Some(1), Some(("weights.bin", "4", Some("3"))));
        save_model(dir, &output_graph(&initializer, Some(1)))?;
        assert!(
            !stream_model_ready(dir, false)?,
            "declared length shorter than the tensor"
        );
        Ok(())
    }

    #[test]
    fn onnx_cache_checks_exact_declared_tensor_length() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(dir.join("weights.bin"), [0; 12])?;
        for (dim, length, expected) in [
            (1, None, true),
            (1, Some("3"), false),
            (1, Some("4"), true),
            (1, Some("5"), false),
            (1, Some("0"), true),
            (0, Some("0"), true),
        ] {
            let initializer = tensor(Some(dim), Some(("weights.bin", "3", length)));
            save_model(dir, &output_graph(&initializer, Some(dim)))?;
            assert_eq!(
                stream_model_ready(dir, false)?,
                expected,
                "dim={dim}, length={length:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn onnx_cache_merges_repeated_tensor_segments() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let weights = dir.join("weights.bin");
        let initializer = tensor(Some(8), Some(("weights.bin", "0", None)));

        fs::write(&weights, [0; 4])?;
        for (part, expected) in [([16, 0x80], Some(false)), ([18, 0], None)] {
            let mut broken = initializer.clone();
            message(3, &part, &mut broken);
            save_model(dir, &output_graph(&broken, Some(8)))?;
            let mut bounds = false;
            let path = dir.join("model.onnx");
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut bounds)?,
                expected
            );
            assert_eq!(bounds, expected == Some(false));
        }

        // Both encodings merge to segment [2, 3), which requires one FLOAT.
        for parts in [[[8, 2], [16, 3]], [[16, 3], [8, 2]]] {
            let mut tensor = initializer.clone();
            for part in parts {
                message(3, &part, &mut tensor);
            }
            save_model(dir, &output_graph(&tensor, Some(8)))?;
            assert!(stream_model_ready(dir, false)?, "merge {parts:?}");
        }

        // A later explicit zero overrides begin and preserves the earlier end.
        let mut tensor = initializer;
        message(3, &[8, 2, 16, 3], &mut tensor);
        message(3, &[8, 0], &mut tensor);
        save_model(dir, &output_graph(&tensor, Some(8)))?;
        assert!(!stream_model_ready(dir, false)?);
        fs::write(&weights, [0; 12])?;
        assert!(stream_model_ready(dir, false)?);
        Ok(())
    }

    #[test]
    fn onnx_external_segment_defaults_to_zero_start() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut initializer = tensor(Some(8), Some(("weights.bin", "0", None)));
        message(3, &[0x10, 1], &mut initializer); // segment [0, 1), only end is encoded
        save_model(dir, &output_graph(&initializer, Some(8)))?;
        fs::write(dir.join("weights.bin"), [0; 4])?;
        assert!(stream_model_ready(dir, false)?);
        fs::write(dir.join("weights.bin"), [0; 3])?;
        assert!(!stream_model_ready(dir, false)?);
        Ok(())
    }

    #[test]
    fn onnx_packed_tensor_size_rounds_up() {
        assert_eq!(minimum_tensor_bytes(21, Some(3), None), Some(2)); // UINT4
        assert_eq!(minimum_tensor_bytes(25, Some(5), None), Some(2)); // UINT2
        assert_eq!(minimum_tensor_bytes(27, Some(5), None), Some(4)); // FLOAT6
        assert_eq!(minimum_tensor_bytes(1, Some(u128::MAX), None), None);
        assert_eq!(minimum_tensor_bytes(0, Some(1), None), None);
        assert_eq!(
            minimum_tensor_bytes(1, Some(8), Some(TensorSegment { begin: 2, end: 3 })),
            Some(4),
        );
    }

    #[test]
    fn onnx_cache_checks_sparse_tensors_in_attribute_subgraphs() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut indices = Vec::new();
        integer(1, 1, &mut indices); // dims = [1]
        integer(2, 7, &mut indices); // INT64
        message(9, &0_i64.to_le_bytes(), &mut indices);
        let mut sparse = Vec::new();
        message(
            1,
            &tensor(Some(1), Some(("weights.bin", "0", Some("4")))),
            &mut sparse,
        );
        message(2, &indices, &mut sparse);
        let mut unpacked = sparse.clone();
        integer(3, 1, &mut unpacked);

        let mut then_graph = graph_with_output(b"weights", Some(1));
        message(15, &unpacked, &mut then_graph); // GraphProto.sparse_initializer
        let mut node = Vec::new();
        message(1, b"condition", &mut node);
        message(2, b"result", &mut node);
        message(4, b"If", &mut node);
        for (name, branch) in [
            (b"then_branch".as_slice(), then_graph),
            (
                b"else_branch".as_slice(),
                output_graph(&tensor(Some(1), None), Some(1)),
            ),
        ] {
            let mut attribute = Vec::new();
            message(1, name, &mut attribute);
            message(6, &branch, &mut attribute); // AttributeProto.g
            integer(20, 5, &mut attribute); // GRAPH
            message(5, &attribute, &mut node); // NodeProto.attribute
        }
        let mut condition = Vec::new();
        integer(2, 9, &mut condition); // scalar BOOL
        message(8, b"condition", &mut condition);
        message(9, &[1], &mut condition);
        let mut graph = graph_with_output(b"result", Some(1));
        message(1, &node, &mut graph); // GraphProto.node
        message(5, &condition, &mut graph); // GraphProto.initializer
        save_model(dir, &graph)?;
        assert!(!stream_model_ready(dir, false)?);
        fs::write(dir.join("weights.bin"), [0; 4])?;
        assert!(stream_model_ready(dir, false)?);
        let mut negative = Vec::new();
        integer(3, u64::MAX, &mut negative);
        let mut packed_negative = Vec::new();
        message(3, &negative[1..], &mut packed_negative);
        for (dims, valid) in [
            (&[0x18, 1][..], true),
            (&[0x1a, 1, 1], true),
            (&[0x1a, 1, 0x80], false),
            (&negative, false),
            (&packed_negative, false),
        ] {
            let mut tensor = sparse.clone();
            tensor.extend_from_slice(dims);
            let mut graph = graph_with_output(b"weights", Some(1));
            message(15, &tensor, &mut graph);
            save_model(dir, &graph)?;
            let path = dir.join("model.onnx");
            assert_eq!(external_data_complete(&path)?, valid);
            assert_eq!(
                shared_external_data_complete(&path, &mut HashSet::new(), &mut false)?,
                Some(valid)
            );
        }
        Ok(())
    }

    #[test]
    fn shared_onnx_keeps_repeated_tensor_references_independent() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let canonical = dir.join("model.safetensors");
        fs::write(&canonical, [0; 4])?;
        let prior = dir.join("already-required.bin");
        for (external, preexisting) in [(false, false), (true, false), (false, true)] {
            let mut initializer = tensor(Some(1), None);
            message(
                13,
                &ExternalEntry {
                    key: "location".into(),
                    value: "model.safetensors".into(),
                }
                .encode_to_vec(),
                &mut initializer,
            );
            let mut graph = output_graph(&initializer, Some(1));
            if external {
                message(
                    5,
                    &tensor(Some(1), Some(("model.safetensors", "0", Some("4")))),
                    &mut graph,
                );
            }
            let mut unknown = tensor(Some(1), None);
            integer(14, 2, &mut unknown);
            message(5, &unknown, &mut graph);
            save_model(dir, &graph)?;
            let mut references = HashSet::from([prior.clone()]);
            if preexisting {
                references.insert(canonical.clone());
            }
            assert_eq!(
                shared_external_data_complete(
                    &dir.join("model.onnx"),
                    &mut references,
                    &mut false
                )?,
                None
            );
            assert!(references.contains(&prior));
            assert_eq!(references.contains(&canonical), external || preexisting);
        }
        Ok(())
    }
}
