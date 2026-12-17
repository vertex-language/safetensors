/// Safetensors serializers (in-memory, streaming `BlockingWriter`, and atomic file).
package safetensors

import { HashMap } from "collections"
import { File, OpenOptions, renameBlocking, removeFileBlocking } from "fs"
import { BlockingWriter, BufWriter } from "io"
import "process"
import { Result as StdResult } from "result"
import { Serialize, Serializer } from "serial"
import { SerializeMap, SerializeStruct } from "serial/ser"
import "json"

/// Serializes tensors and optional `__metadata__` into an in-memory `.safetensors`
/// byte buffer.
///
/// Tensors are ordered deterministically by descending element bit size then
/// name ascending, and the JSON header is space-padded so tensor data starts on
/// an 8-byte boundary.
public func serialize<V: View>(
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<Vec<uint8>> {
    var totalPayload: uint = 0
    var i: uint = 0
    while i < tensors.len() {
        let len = tensors[i].1.dataLen()
        match totalPayload.checkedAdd(len) {
            Some(v) => { totalPayload = v }
            None => return Err(Error.new(ErrorKind.ShapeOverflow, String.from("total tensor payload size overflow")))
        }
        i += 1
    }
    var out: Vec<uint8> = Vec.withCapacity(totalPayload + 256)
    let _ = serializeToWriterBlocking(&mut out, tensors, metadata)?
    Ok(out)
}

/// Streams a complete `.safetensors` file directly into `writer`, returning
/// total bytes written without buffering the tensor payload a second time.
public func serializeToWriterBlocking<V: View, W: BlockingWriter>(
    writer: &mut W,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<uint64> {
    let plan = buildSerializePlan(tensors, metadata)?
    let headerBytes = encodePaddedHeader(&plan)?
    let headerLen = headerBytes.len() as uint64
    let prefix = headerLen.toLeBytes()

    writeAllBlocking(writer, &prefix[..])?
    writeAllBlocking(writer, headerBytes.asSlice())?

    var written: uint64 = 8 + headerLen
    var i: uint = 0
    while i < plan.entries.len() {
        let idx = plan.entries[i].inputIndex
        let v = tensors[idx].1
        let expectedLen = plan.entries[i].end - plan.entries[i].begin
        let raw = v.data()
        let slice: &[uint8] = &*raw
        if slice.len() != expectedLen {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format(
                    "tensor `{}` data() returned {} bytes, expected {expectedLen} bytes",
                    tensors[idx].0,
                    slice.len(),
                ),
            ))
        }
        if !slice.isEmpty() {
            writeAllBlocking(writer, slice)?
            written += slice.len() as uint64
        }
        i += 1
    }
    Ok(written)
}

/// Serializes tensors atomically to `path` via a temporary sibling file and
/// rename, preventing partially written checkpoints on interruption.
public func serializeToFileBlocking<V: View>(
    path: &string,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<()> {
    let pid = process.id()
    let tmpPath = format("{path}.tmp.{pid}")
    let file = match OpenOptions.new().write(true).create(true).truncate(true).openBlocking(tmpPath.asStr()) {
        Ok(f) => f
        Err(e) => return Err(Error.fromIo(e))
    }
    var buf = BufWriter.withCapacity(65536, file)
    let res = serializeToWriterBlocking(&mut buf, tensors, metadata)
    match res {
        Err(e) => {
            let _ = removeFileBlocking(tmpPath.asStr())
            return Err(e)
        }
        Ok(_) => {}
    }
    if let Err(e) = buf.flushBlocking() {
        let _ = removeFileBlocking(tmpPath.asStr())
        return Err(Error.fromIo(e))
    }
    // Best-effort sync before rename.
    let _ = buf.getRef().syncAllBlocking()
    if let Err(e) = renameBlocking(tmpPath.asStr(), path) {
        let _ = removeFileBlocking(tmpPath.asStr())
        return Err(Error.fromIo(e))
    }
    Ok(())
}

internal func writeAllBlocking<W: BlockingWriter>(writer: &mut W, bytes: &[uint8]) -> Result<()> {
    var off: uint = 0
    while off < bytes.len() {
        match writer.writeBlocking(&bytes[off..]) {
            Ok(0) => return Err(Error.new(ErrorKind.Io, String.from("write returned 0 bytes")))
            Ok(n) => { off += n }
            Err(e) => return Err(Error.fromIo(e))
        }
    }
    Ok(())
}

// --- Deterministic serialization plan + padded JSON header ---

struct PlannedEntry {
    name: string
    dtype: DType
    shape: Vec<uint>
    begin: uint
    end: uint
    inputIndex: uint
}

struct SerializePlan {
    metadata: Option<Vec<(string, string)>>
    entries: Vec<PlannedEntry>
}

func buildSerializePlan<V: View>(
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
) -> Result<SerializePlan> {
    // Reject duplicate names and validate each tensor's byte length against dtype + shape.
    var seen: HashMap<string, bool> = HashMap.withCapacity(tensors.len())
    var order: Vec<(uint, uint, string)> = Vec.withCapacity(tensors.len()) // (bitSize, inputIndex, name)
    var i: uint = 0
    while i < tensors.len() {
        let name = tensors[i].0
        if name == "__metadata__" {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                String.from("tensor name `__metadata__` is reserved by the safetensors specification"),
            ))
        }
        let ownedName = String.from(name)
        if seen.containsKey(&ownedName) {
            return Err(Error.new(ErrorKind.DuplicateTensorName, format("duplicate tensor name `{name}`")))
        }
        seen.insert(ownedName.clone(), true)
        let v = tensors[i].1
        let expected = v.dtype().checkedByteLen(v.shape())?
        let actual = v.dataLen()
        if actual != expected {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format(
                    "tensor `{name}` reports {actual} bytes, expected {expected} bytes for {} {:?}",
                    v.dtype().asStr(),
                    v.shape(),
                ),
            ))
        }
        order.push((v.dtype().bitSize(), i, ownedName))
        i += 1
    }

    // Sort descending by element bit size, then ascending by name for alignment & determinism.
    sortOrder(&mut order)

    var entries: Vec<PlannedEntry> = Vec.withCapacity(order.len())
    var cursor: uint = 0
    i = 0
    while i < order.len() {
        let (_, idx, name) = &order[i]
        let v = tensors[*idx].1
        let len = v.dataLen()
        let end = match cursor.checkedAdd(len) {
            Some(e) => e
            None => return Err(Error.new(ErrorKind.ShapeOverflow, String.from("serialized tensor offset overflow")))
        }
        var sh: Vec<uint> = Vec.withCapacity(v.shape().len())
        sh.extendFromSlice(v.shape())
        entries.push(PlannedEntry {
            name: name.clone(),
            dtype: v.dtype(),
            shape: sh,
            begin: cursor,
            end,
            inputIndex: *idx,
        })
        cursor = end
        i += 1
    }

    let sortedMeta: Option<Vec<(string, string)>> = match metadata {
        Some(m) => {
            var pairs: Vec<(string, string)> = Vec.withCapacity(m.len())
            for (k, v) in m.iter() {
                pairs.push((k.clone(), v.clone()))
            }
            sortStringPairs(&mut pairs)
            Some(pairs)
        }
        None => None
    }

    Ok(SerializePlan { metadata: sortedMeta, entries })
}

func sortOrder(items: &mut Vec<(uint, uint, string)>) {
    let n = items.len()
    if n <= 1 { return }
    var start = n / 2
    while start > 0 {
        start -= 1
        siftDownOrder(items, start, n)
    }
    var end = n
    while end > 1 {
        end -= 1
        items.swap(0, end)
        siftDownOrder(items, 0, end)
    }
}

func orderLess(a: &(uint, uint, string), b: &(uint, uint, string)) -> bool {
    if a.0 != b.0 { return a.0 > b.0 } // descending bit size
    a.2.asStr() < b.2.asStr()          // ascending name
}

func siftDownOrder(items: &mut Vec<(uint, uint, string)>, var root: uint, end: uint) {
    loop {
        let left = 2 * root + 1
        if left >= end { break }
        var swapIdx = root
        if orderLess(&items[swapIdx], &items[left]) { swapIdx = left }
        let right = left + 1
        if right < end && orderLess(&items[swapIdx], &items[right]) { swapIdx = right }
        if swapIdx == root { break }
        items.swap(root, swapIdx)
        root = swapIdx
    }
}

internal func sortStringPairs(items: &mut Vec<(string, string)>) {
    let n = items.len()
    if n <= 1 { return }
    var start = n / 2
    while start > 0 {
        start -= 1
        siftDownPairs(items, start, n)
    }
    var end = n
    while end > 1 {
        end -= 1
        items.swap(0, end)
        siftDownPairs(items, 0, end)
    }
}

func siftDownPairs(items: &mut Vec<(string, string)>, var root: uint, end: uint) {
    loop {
        let left = 2 * root + 1
        if left >= end { break }
        var swapIdx = root
        if items[swapIdx].0.asStr() < items[left].0.asStr() { swapIdx = left }
        let right = left + 1
        if right < end && items[swapIdx].0.asStr() < items[right].0.asStr() { swapIdx = right }
        if swapIdx == root { break }
        items.swap(root, swapIdx)
        root = swapIdx
    }
}

// Custom `Serialize` wrappers so header JSON emits exact key ordering and exact
// field names (`dtype`, `shape`, `data_offsets`, `__metadata__`).

struct SerStringPairs<a> {
    pairs: &a [(string, string)]
}

implement<a> Serialize for SerStringPairs<a> {
    func serialize<S: Serializer>(&self, serializer: S) -> StdResult<S.Ok, S.Error> {
        var map = serializer.serializeMap(Some(self.pairs.len()))?
        var i: uint = 0
        while i < self.pairs.len() {
            map.serializeEntry(&self.pairs[i].0, &self.pairs[i].1)?
            i += 1
        }
        map.end()
    }
}

struct SerTensorEntry<a> {
    entry: &a PlannedEntry
}

implement<a> Serialize for SerTensorEntry<a> {
    func serialize<S: Serializer>(&self, serializer: S) -> StdResult<S.Ok, S.Error> {
        var st = serializer.serializeStruct("TensorInfo", 3)?
        st.serializeField("dtype", self.entry.dtype.asStr())?
        let shape64: Vec<uint64> = self.entry.shape.iter().map(func(d) { *d as uint64 }).collect()
        st.serializeField("shape", &shape64)?
        let offsets: [uint64; 2] = [self.entry.begin as uint64, self.entry.end as uint64]
        st.serializeField("data_offsets", &offsets)?
        st.end()
    }
}

struct SerHeader<a> {
    plan: &a SerializePlan
}

implement<a> Serialize for SerHeader<a> {
    func serialize<S: Serializer>(&self, serializer: S) -> StdResult<S.Ok, S.Error> {
        let extra: uint = if self.plan.metadata.isSome() { 1 } else { 0 }
        var map = serializer.serializeMap(Some(self.plan.entries.len() + extra))?
        if let Some(meta) = &self.plan.metadata {
            let sp = SerStringPairs { pairs: meta.asSlice() }
            map.serializeEntry("__metadata__", &sp)?
        }
        var i: uint = 0
        while i < self.plan.entries.len() {
            let entry = &self.plan.entries[i]
            let ste = SerTensorEntry { entry }
            map.serializeEntry(&entry.name, &ste)?
            i += 1
        }
        map.end()
    }
}

func encodePaddedHeader(plan: &SerializePlan) -> Result<Vec<uint8>> {
    let ser = SerHeader { plan }
    var headerBytes = match json.toVec(&ser) {
        Ok(b) => b
        Err(e) => return Err(Error.new(ErrorKind.InvalidHeaderJson, format("failed to encode header JSON: {e}")))
    }
    // Pad with trailing ASCII spaces (`0x20`) so `8 + headerLen` is 8-byte aligned.
    let rem = headerBytes.len() % 8
    if rem != 0 {
        var pad = 8 - rem
        while pad > 0 {
            headerBytes.push(b' ')
            pad -= 1
        }
    }
    if headerBytes.len() > MAX_HEADER_SIZE {
        return Err(Error.new(
            ErrorKind.HeaderTooLarge,
            format("encoded header size {} exceeds maximum {MAX_HEADER_SIZE} bytes", headerBytes.len()),
        ))
    }
    Ok(headerBytes)
}
