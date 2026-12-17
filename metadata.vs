/// Safetensors header metadata, strict JSON parsing (with duplicate-key
/// rejection), and exhaustive offset validation.
package safetensors

import { HashMap } from "collections"
import { Formatter, Result as FmtResult } from "fmt"
import { Result as StdResult } from "result"
import "str"
import { Deserialize, Deserializer } from "serial"
import { Visitor, MapAccess, Error as DeError } from "serial/de"
import "json"

/// Maximum allowed JSON header size in bytes (100 MB per Safetensors spec).
public const MAX_HEADER_SIZE: uint = 100_000_000

/// Metadata for a single tensor entry inside a `.safetensors` file.
@derive(Clone, PartialEq, Eq, Debug)
public struct TensorInfo {
    public dtype: DType
    public shape: Vec<uint>
    public dataOffsets: (uint, uint)
}

implement TensorInfo {
    /// Byte length of this tensor's payload (`end - begin`).
    public func nbytes(&self) -> uint {
        self.dataOffsets.1 - self.dataOffsets.0
    }

    /// Total element count implied by `self.shape`.
    public func nelems(&self) -> uint {
        DType.checkedNelems(self.shape.asSlice()).unwrapOr(0)
    }
}

/// Validated metadata header of a `.safetensors` file.
@derive(Clone, Debug)
public struct Metadata {
    metadata: Option<HashMap<string, string>>
    tensors: HashMap<string, TensorInfo>
    /// Deterministic insertion / offset-sorted name order for listing.
    orderedNames: Vec<string>
    dataLen: uint
}

implement Metadata {
    /// Optional `__metadata__` string-to-string key-value map.
    public func metadata(&self) -> Option<&HashMap<string, string>> {
        self.metadata.asRef()
    }

    /// Map of tensor name to validated `TensorInfo`.
    public func tensors(&self) -> &HashMap<string, TensorInfo> {
        &self.tensors
    }

    /// Looks up a single tensor's `TensorInfo` by name.
    public func info(&self, name: &string) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Lists all tensor names (ordered by data offset).
    public func names(&self) -> Vec<&string> {
        var out: Vec<&string> = Vec.withCapacity(self.orderedNames.len())
        var i: uint = 0
        while i < self.orderedNames.len() {
            out.push(self.orderedNames[i].asStr())
            i += 1
        }
        out
    }

    /// Returns `true` if a tensor with `name` exists in this file.
    public func contains(&self, name: &string) -> bool {
        self.tensors.containsKey(name)
    }

    /// Number of tensors in this file.
    public func len(&self) -> uint { self.tensors.len() }

    /// Returns `true` if there are zero tensors.
    public func isEmpty(&self) -> bool { self.tensors.isEmpty() }

    /// Total validated length in bytes of the raw tensor data buffer.
    public func dataLen(&self) -> uint { self.dataLen }
}

// --- Strict streaming JSON deserialization (rejects duplicate keys) ---

struct RawStringMap {
    map: HashMap<string, string>
}

struct RawStringMapVisitor

implement<de> Visitor<de> for RawStringMapVisitor {
    type Value = RawStringMap

    func expecting(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr("a JSON object mapping strings to strings")
    }

    func visitMap<A: MapAccess<de>>(self, var map: A) -> StdResult<RawStringMap, A.Error> {
        var out: HashMap<string, string> = HashMap.new()
        while let Some(k) = map.nextKey<string>()? {
            if out.containsKey(&k) {
                return Err(DeError.custom(format("DUPLICATE_META_KEY: `{k}`")))
            }
            let v: string = map.nextValue<string>()?
            out.insert(k, v)
        }
        Ok(RawStringMap { map: out })
    }
}

implement<de> Deserialize<de> for RawStringMap {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> StdResult<RawStringMap, D.Error> {
        deserializer.deserializeMap(RawStringMapVisitor)
    }
}

struct RawTensorInfo {
    dtype: string
    shape: Vec<uint64>
    dataOffsets: [uint64; 2]
}

struct RawTensorInfoVisitor

implement<de> Visitor<de> for RawTensorInfoVisitor {
    type Value = RawTensorInfo

    func expecting(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr("a tensor info object with `dtype`, `shape`, and `data_offsets`")
    }

    func visitMap<A: MapAccess<de>>(self, var map: A) -> StdResult<RawTensorInfo, A.Error> {
        var dtype: Option<string> = None
        var shape: Option<Vec<uint64>> = None
        var offsets: Option<[uint64; 2]> = None
        while let Some(k) = map.nextKey<string>()? {
            match k.asStr() {
                "dtype" => {
                    if dtype.isSome() {
                        return Err(DeError.duplicateField("dtype"))
                    }
                    dtype = Some(map.nextValue<string>()?)
                }
                "shape" => {
                    if shape.isSome() {
                        return Err(DeError.duplicateField("shape"))
                    }
                    shape = Some(map.nextValue<Vec<uint64>>()?)
                }
                "data_offsets" => {
                    if offsets.isSome() {
                        return Err(DeError.duplicateField("data_offsets"))
                    }
                    let arr: Vec<uint64> = map.nextValue<Vec<uint64>>()?
                    if arr.len() != 2 {
                        return Err(DeError.custom("`data_offsets` must contain exactly 2 integers"))
                    }
                    offsets = Some([arr[0], arr[1]])
                }
                other => {
                    return Err(DeError.custom(format("unknown tensor info field `{other}`")))
                }
            }
        }
        let d = match dtype {
            Some(v) => v
            None => return Err(DeError.missingField("dtype"))
        }
        let s = match shape {
            Some(v) => v
            None => return Err(DeError.missingField("shape"))
        }
        let o = match offsets {
            Some(v) => v
            None => return Err(DeError.missingField("data_offsets"))
        }
        Ok(RawTensorInfo { dtype: d, shape: s, dataOffsets: o })
    }
}

implement<de> Deserialize<de> for RawTensorInfo {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> StdResult<RawTensorInfo, D.Error> {
        deserializer.deserializeMap(RawTensorInfoVisitor)
    }
}

struct RawHeader {
    metadata: Option<HashMap<string, string>>
    tensors: Vec<(string, RawTensorInfo)>
}

struct RawHeaderVisitor

implement<de> Visitor<de> for RawHeaderVisitor {
    type Value = RawHeader

    func expecting(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr("a safetensors JSON header object")
    }

    func visitMap<A: MapAccess<de>>(self, var map: A) -> StdResult<RawHeader, A.Error> {
        var metadata: Option<HashMap<string, string>> = None
        var seen: HashMap<string, bool> = HashMap.new()
        var tensors: Vec<(string, RawTensorInfo)> = Vec.new()
        while let Some(k) = map.nextKey<string>()? {
            if k.asStr() == "__metadata__" {
                if metadata.isSome() {
                    return Err(DeError.custom("DUPLICATE_KEY: `__metadata__`"))
                }
                let rawMeta: RawStringMap = map.nextValue<RawStringMap>()?
                metadata = Some(rawMeta.map)
            } else {
                if seen.containsKey(&k) {
                    return Err(DeError.custom(format("DUPLICATE_KEY: `{k}`")))
                }
                seen.insert(k.clone(), true)
                let info: RawTensorInfo = map.nextValue<RawTensorInfo>()?
                tensors.push((k, info))
            }
        }
        Ok(RawHeader { metadata, tensors })
    }
}

implement<de> Deserialize<de> for RawHeader {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> StdResult<RawHeader, D.Error> {
        deserializer.deserializeMap(RawHeaderVisitor)
    }
}

// --- Header length decoding & full structural validation ---

/// Parses and validates the 8-byte little-endian header length prefix against
/// `totalLen` and `MAX_HEADER_SIZE`, returning `headerLen`.
internal func parseHeaderLen(prefix: &[uint8], totalLen: uint64) -> Result<uint> {
    if totalLen < 8 || prefix.len() < 8 {
        return Err(Error.new(
            ErrorKind.HeaderTooSmall,
            format("safetensors input is too small ({totalLen} bytes; minimum is 8)"),
        ))
    }
    let rawLen = uint64.fromLeBytes([
        prefix[0], prefix[1], prefix[2], prefix[3],
        prefix[4], prefix[5], prefix[6], prefix[7],
    ])
    if rawLen > (MAX_HEADER_SIZE as uint64) {
        return Err(Error.new(
            ErrorKind.HeaderTooLarge,
            format("safetensors header size {rawLen} exceeds maximum {MAX_HEADER_SIZE} bytes"),
        ))
    }
    let headerLen = rawLen as uint
    let headerEnd = match (8 as uint64).checkedAdd(rawLen) {
        Some(v) => v
        None => return Err(Error.new(ErrorKind.HeaderTooLarge, String.from("safetensors header length overflow")))
    }
    if headerEnd > totalLen {
        return Err(Error.new(
            ErrorKind.HeaderTooSmall,
            format("safetensors header claims {headerLen} bytes (+ 8 prefix), but input is only {totalLen} bytes"),
        ))
    }
    Ok(headerLen)
}

/// Parses and validates the UTF-8 JSON header bytes against `dataBufferLen`.
internal func parseAndValidateHeader(headerBytes: &[uint8], dataBufferLen: uint64) -> Result<Metadata> {
    if headerBytes.isEmpty() {
        return Err(Error.new(ErrorKind.InvalidHeaderJson, String.from("safetensors header is empty")))
    }
    let headerStr = match str.fromUtf8(headerBytes) {
        Ok(s) => s
        Err(e) => return Err(Error.new(ErrorKind.InvalidHeaderUtf8, format("invalid UTF-8 in safetensors header: {e}")))
    }
    // Canonical spec requires a JSON object starting with '{' (no leading BOM/junk).
    if headerBytes[0] != b'{' {
        return Err(Error.new(
            ErrorKind.InvalidHeaderJson,
            String.from("safetensors header must start with `{`"),
        ))
    }

    let raw: RawHeader = match json.fromStr<RawHeader>(headerStr) {
        Ok(h) => h
        Err(e) => {
            let msg = format("{e}")
            if msg.contains("DUPLICATE_KEY:") || msg.contains("DUPLICATE_META_KEY:") {
                return Err(Error.new(ErrorKind.DuplicateTensorName, msg))
            }
            if e.isSyntax() || e.isEof() {
                return Err(Error.new(ErrorKind.InvalidHeaderJson, format("invalid safetensors JSON header: {msg}")))
            }
            return Err(Error.new(ErrorKind.InvalidHeaderDeserialization, format("invalid safetensors header structure: {msg}")))
        }
    }

    if dataBufferLen > (uint.MAX as uint64) {
        return Err(Error.new(ErrorKind.InvalidOffset, String.from("data buffer exceeds addressable size")))
    }
    let bufLen = dataBufferLen as uint

    var tensors: HashMap<string, TensorInfo> = HashMap.withCapacity(raw.tensors.len())
    var spans: Vec<(uint, uint, string)> = Vec.withCapacity(raw.tensors.len())

    var i: uint = 0
    while i < raw.tensors.len() {
        let (name, rinfo) = &raw.tensors[i]
        let dtype = DType.fromStr(rinfo.dtype.asStr())?

        var shape: Vec<uint> = Vec.withCapacity(rinfo.shape.len())
        var d: uint = 0
        while d < rinfo.shape.len() {
            let dim = rinfo.shape[d]
            if dim > (uint.MAX as uint64) {
                return Err(Error.new(ErrorKind.ShapeOverflow, format("dimension {dim} in tensor `{name}` overflows uint")))
            }
            shape.push(dim as uint)
            d += 1
        }

        let begin64 = rinfo.dataOffsets[0]
        let end64 = rinfo.dataOffsets[1]
        if begin64 > end64 || end64 > dataBufferLen {
            return Err(Error.new(
                ErrorKind.InvalidOffset,
                format(
                    "tensor `{name}` has out-of-bounds or inverted offsets [{begin64}, {end64}] (data length {dataBufferLen})",
                ),
            ))
        }
        let begin = begin64 as uint
        let end = end64 as uint

        let expectedLen = dtype.checkedByteLen(shape.asSlice())?
        let actualLen = end - begin
        if actualLen != expectedLen {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format(
                    "tensor `{name}` offset span is {actualLen} bytes, expected {expectedLen} bytes for {} {:?}",
                    dtype.asStr(),
                    shape.asSlice(),
                ),
            ))
        }

        tensors.insert(name.clone(), TensorInfo { dtype, shape, dataOffsets: (begin, end) })
        spans.push((begin, end, name.clone()))
        i += 1
    }

    // Sort spans by `(begin, end)` ascending to verify exhaustive, gap-free,
    // non-overlapping coverage of `[0..bufLen]`.
    sortSpans(&mut spans)

    var cursor: uint = 0
    var orderedNames: Vec<string> = Vec.withCapacity(spans.len())
    i = 0
    while i < spans.len() {
        let begin = spans[i].0
        let end = spans[i].1
        let name = spans[i].2.asStr()
        if begin < cursor {
            return Err(Error.new(
                ErrorKind.OverlappingOffsets,
                format("tensor `{name}` starts at {begin}, overlapping previous tensor ending at {cursor}"),
            ))
        }
        if begin > cursor {
            return Err(Error.new(
                ErrorKind.IncompleteMetadata,
                format("gap in data buffer between bytes {cursor} and {begin} before tensor `{name}`"),
            ))
        }
        cursor = end
        orderedNames.push(spans[i].2.clone())
        i += 1
    }

    if cursor != bufLen {
        return Err(Error.new(
            ErrorKind.IncompleteMetadata,
            format("data buffer has {} unaccounted trailing bytes (covered {cursor} of {bufLen})", bufLen - cursor),
        ))
    }

    Ok(Metadata {
        metadata: raw.metadata,
        tensors,
        orderedNames,
        dataLen: bufLen,
    })
}

/// Deterministic merge-sort / insertion-sort for `(begin, end, name)` spans.
func sortSpans(spans: &mut Vec<(uint, uint, string)>) {
    let n = spans.len()
    if n <= 1 {
        return
    }
    // Simple O(n log n) heapsort in-place (zero extra allocations, guaranteed worst-case).
    var start = n / 2
    while start > 0 {
        start -= 1
        siftDownSpans(spans, start, n)
    }
    var end = n
    while end > 1 {
        end -= 1
        spans.swap(0, end)
        siftDownSpans(spans, 0, end)
    }
}

func spanLess(a: &(uint, uint, string), b: &(uint, uint, string)) -> bool {
    if a.0 != b.0 { return a.0 < b.0 }
    if a.1 != b.1 { return a.1 < b.1 }
    a.2.asStr() < b.2.asStr()
}

func siftDownSpans(spans: &mut Vec<(uint, uint, string)>, var root: uint, end: uint) {
    loop {
        let left = 2 * root + 1
        if left >= end {
            break
        }
        var swapIdx = root
        if spanLess(&spans[swapIdx], &spans[left]) {
            swapIdx = left
        }
        let right = left + 1
        if right < end && spanLess(&spans[swapIdx], &spans[right]) {
            swapIdx = right
        }
        if swapIdx == root {
            break
        }
        spans.swap(root, swapIdx)
        root = swapIdx
    }
}
