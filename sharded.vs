/// Sharded `.safetensors` checkpoints (`model.safetensors.index.json`),
/// unified single/multi-shard `Checkpoint` loader, and sharded checkpoint writer.
package safetensors

import { HashMap } from "collections"
import { createDirAllBlocking, metadataBlocking, readTextBlocking, writeTextBlocking } from "fs"
import { Formatter, Result as FmtResult } from "fmt"
import { Path } from "path"
import { Result as StdResult } from "result"
import { Serialize, Serializer, Deserialize, Deserializer } from "serial"
import { Visitor, MapAccess, Error as DeError } from "serial/de"
import { SerializeMap, SerializeStruct } from "serial/ser"
import "json"

/// Default maximum shard size (5 GiB) when writing sharded checkpoints.
public const DEFAULT_MAX_SHARD_SIZE: uint64 = 5 * 1024 * 1024 * 1024

/// Parsed `model.safetensors.index.json` mapping tensor names to shard filenames.
@derive(Clone, Debug)
public struct ShardedIndex {
    totalSize: Option<uint64>
    weightMap: HashMap<string, string>
    shardFiles: Vec<string>
}

implement ShardedIndex {
    /// Parses and validates a `model.safetensors.index.json` JSON string.
    ///
    /// Rejects unsafe shard filenames containing absolute paths, `..` traversal
    /// segments, backslashes, or NUL bytes (`ErrorKind.UnsafeShardPath`).
    public func fromStr(s: &string) -> Result<ShardedIndex> {
        let raw: RawIndex = match json.fromStr<RawIndex>(s) {
            Ok(v) => v
            Err(e) => return Err(Error.new(ErrorKind.InvalidIndex, format("invalid safetensors index JSON: {e}")))
        }
        var seenShards: HashMap<string, bool> = HashMap.new()
        var shardFiles: Vec<string> = Vec.new()
        for (tensorName, shardName) in raw.weightMap.iter() {
            validateShardFilename(shardName.asStr())?
            if !seenShards.containsKey(shardName) {
                seenShards.insert(shardName.clone(), true)
                shardFiles.push(shardName.clone())
            }
            let _ = tensorName
        }
        sortStrings(&mut shardFiles)
        Ok(ShardedIndex {
            totalSize: raw.totalSize,
            weightMap: raw.weightMap,
            shardFiles,
        })
    }

    /// Reads and validates an index file from disk.
    public func fromFileBlocking(path: &string) -> Result<ShardedIndex> {
        let text = match readTextBlocking(path) {
            Ok(t) => t
            Err(e) => return Err(Error.fromIo(e))
        }
        ShardedIndex.fromStr(text.asStr())
    }

    /// Optional `metadata.total_size` reported by the index.
    public func totalSize(&self) -> Option<uint64> { self.totalSize }

    /// Map of tensor name -> relative shard filename.
    public func weightMap(&self) -> &HashMap<string, string> { &self.weightMap }

    /// Looks up which shard file contains `name`.
    public func shardFor(&self, name: &string) -> Option<&string> {
        match self.weightMap.get(name) {
            Some(s) => Some(s.asStr())
            None => None
        }
    }

    /// Sorted list of distinct shard filenames referenced by the index.
    public func shardFiles(&self) -> Vec<&string> {
        var out: Vec<&string> = Vec.withCapacity(self.shardFiles.len())
        var i: uint = 0
        while i < self.shardFiles.len() {
            out.push(self.shardFiles[i].asStr())
            i += 1
        }
        out
    }
}

/// Validates that `name` is a safe relative filename inside the checkpoint
/// directory (rejects empty names, absolute paths, `..`, backslashes, and NUL).
internal func validateShardFilename(name: &string) -> Result<()> {
    if name.isEmpty() {
        return Err(Error.new(ErrorKind.UnsafeShardPath, String.from("empty shard filename in weight_map")))
    }
    let bytes = name.asBytes()
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return Err(Error.new(ErrorKind.UnsafeShardPath, format("absolute shard path `{name}` is not allowed")))
    }
    // Reject Windows drive-letter prefixes like `C:...` and any backslash or NUL.
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(Error.new(ErrorKind.UnsafeShardPath, format("drive-prefixed shard path `{name}` is not allowed")))
    }
    var i: uint = 0
    while i < bytes.len() {
        if bytes[i] == 0 || bytes[i] == b'\\' {
            return Err(Error.new(ErrorKind.UnsafeShardPath, format("unsafe character in shard path `{name}`")))
        }
        i += 1
    }
    // Reject any `..` path segment.
    for seg in name.split('/') {
        if seg == ".." || seg == "." || seg.isEmpty() {
            return Err(Error.new(ErrorKind.UnsafeShardPath, format("unsafe path segment in shard filename `{name}`")))
        }
    }
    Ok(())
}

// --- RawIndex JSON deserialization ---

struct RawIndexMeta {
    totalSize: Option<uint64>
}

struct RawIndexMetaVisitor

implement<de> Visitor<de> for RawIndexMetaVisitor {
    type Value = RawIndexMeta
    func expecting(&self, f: &mut Formatter) -> FmtResult { f.writeStr("an index metadata object") }
    func visitMap<A: MapAccess<de>>(self, var map: A) -> StdResult<RawIndexMeta, A.Error> {
        var totalSize: Option<uint64> = None
        while let Some(k) = map.nextKey<string>()? {
            if k.asStr() == "total_size" {
                let v: json.Value = map.nextValue<json.Value>()?
                if let Some(n) = v.asU64() {
                    totalSize = Some(n)
                } else if let Some(s) = v.asStr() {
                    if let Ok(n) = s.parse<uint64>() {
                        totalSize = Some(n)
                    }
                }
            } else {
                let _: json.Value = map.nextValue<json.Value>()?
            }
        }
        Ok(RawIndexMeta { totalSize })
    }
}

implement<de> Deserialize<de> for RawIndexMeta {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> StdResult<RawIndexMeta, D.Error> {
        deserializer.deserializeMap(RawIndexMetaVisitor)
    }
}

struct RawIndex {
    totalSize: Option<uint64>
    weightMap: HashMap<string, string>
}

struct RawIndexVisitor

implement<de> Visitor<de> for RawIndexVisitor {
    type Value = RawIndex
    func expecting(&self, f: &mut Formatter) -> FmtResult { f.writeStr("a safetensors sharded index object") }
    func visitMap<A: MapAccess<de>>(self, var map: A) -> StdResult<RawIndex, A.Error> {
        var totalSize: Option<uint64> = None
        var weightMap: Option<HashMap<string, string>> = None
        while let Some(k) = map.nextKey<string>()? {
            match k.asStr() {
                "metadata" => {
                    let meta: RawIndexMeta = map.nextValue<RawIndexMeta>()?
                    totalSize = meta.totalSize
                }
                "weight_map" => {
                    let rawMap: RawStringMap = map.nextValue<RawStringMap>()?
                    weightMap = Some(rawMap.map)
                }
                _ => {
                    let _: json.Value = map.nextValue<json.Value>()?
                }
            }
        }
        let wm = match weightMap {
            Some(m) => m
            None => return Err(DeError.missingField("weight_map"))
        }
        Ok(RawIndex { totalSize, weightMap: wm })
    }
}

implement<de> Deserialize<de> for RawIndex {
    func deserialize<D: Deserializer<de>>(deserializer: D) -> StdResult<RawIndex, D.Error> {
        deserializer.deserializeMap(RawIndexVisitor)
    }
}

// --- Unified single-file or sharded mmap Checkpoint ---

/// Unified zero-copy checkpoint backed by one or more memory-mapped `.safetensors`
/// shards (`feature = "mmap"`).
@cfg(feature = "mmap")
@derive(Debug)
public struct Checkpoint {
    shards: Vec<MmapFile>
    tensorToShard: HashMap<string, uint>
    orderedNames: Vec<string>
}

@cfg(feature = "mmap")
implement Checkpoint {
    /// Opens a `.safetensors` checkpoint from `path`, transparently supporting:
    /// - a single `.safetensors` file,
    /// - a `*.safetensors.index.json` file, or
    /// - a directory containing `model.safetensors.index.json` or `model.safetensors`.
    public func openBlocking(path: &string) -> Result<Checkpoint> {
        let meta = match metadataBlocking(path) {
            Ok(m) => m
            Err(e) => return Err(Error.fromIo(e))
        }
        if meta.isDir() {
            let dir = Path.from(path)
            let indexPath = dir.join("model.safetensors.index.json")
            if metadataBlocking(indexPath.asStr()).isOk() {
                return Checkpoint.openIndexBlocking(indexPath.asStr())
            }
            let singlePath = dir.join("model.safetensors")
            if metadataBlocking(singlePath.asStr()).isOk() {
                return Checkpoint.openShardsBlocking(&[singlePath.intoString()])
            }
            return Err(Error.new(
                ErrorKind.InvalidIndex,
                format("directory `{path}` contains neither `model.safetensors.index.json` nor `model.safetensors`"),
            ))
        }
        if path.endsWith(".json") {
            return Checkpoint.openIndexBlocking(path)
        }
        Checkpoint.openShardsBlocking(&[String.from(path)])
    }

    /// Opens a sharded checkpoint described by an index file (`*.index.json`).
    public func openIndexBlocking(indexPath: &string) -> Result<Checkpoint> {
        let index = ShardedIndex.fromFileBlocking(indexPath)?
        let idxPath = Path.from(indexPath)
        let parent = match idxPath.parent() {
            Some(p) => Path.from(p)
            None => Path.from(".")
        }
        let shardRel = index.shardFiles()
        var shardPaths: Vec<string> = Vec.withCapacity(shardRel.len())
        var i: uint = 0
        while i < shardRel.len() {
            shardPaths.push(parent.join(shardRel[i]).intoString())
            i += 1
        }
        let ckpt = Checkpoint.openShardsBlocking(shardPaths.asSlice())?
        // Verify every tensor named in the index exists in its declared shard.
        for (tensorName, relFile) in index.weightMap().iter() {
            if !ckpt.contains(tensorName.asStr()) {
                return Err(Error.new(
                    ErrorKind.TensorNotFound,
                    format("index references tensor `{tensorName}` in `{relFile}`, which was not found"),
                ))
            }
        }
        Ok(ckpt)
    }

    /// Opens an explicit list of `.safetensors` shard files as one `Checkpoint`.
    public func openShardsBlocking(paths: &[string]) -> Result<Checkpoint> {
        if paths.isEmpty() {
            return Err(Error.new(ErrorKind.InvalidIndex, String.from("cannot open Checkpoint with zero shards")))
        }
        var shards: Vec<MmapFile> = Vec.withCapacity(paths.len())
        var tensorToShard: HashMap<string, uint> = HashMap.new()
        var orderedNames: Vec<string> = Vec.new()

        var sIdx: uint = 0
        while sIdx < paths.len() {
            let shard = MmapFile.openBlocking(paths[sIdx].asStr())?
            let names = shard.names()
            var j: uint = 0
            while j < names.len() {
                let name = String.from(names[j])
                if tensorToShard.containsKey(&name) {
                    return Err(Error.new(
                        ErrorKind.DuplicateTensorName,
                        format("tensor `{name}` appears in multiple shards"),
                    ))
                }
                tensorToShard.insert(name.clone(), sIdx)
                orderedNames.push(name)
                j += 1
            }
            shards.push(shard)
            sIdx += 1
        }

        Ok(Checkpoint { shards, tensorToShard, orderedNames })
    }

    /// Number of mapped shard files backing this checkpoint.
    public func shardCount(&self) -> uint { self.shards.len() }

    /// Total number of tensors across all shards.
    public func len(&self) -> uint { self.orderedNames.len() }

    /// Returns `true` if there are zero tensors.
    public func isEmpty(&self) -> bool { self.orderedNames.isEmpty() }

    /// Lists all tensor names across all shards.
    public func names(&self) -> Vec<&string> {
        var out: Vec<&string> = Vec.withCapacity(self.orderedNames.len())
        var i: uint = 0
        while i < self.orderedNames.len() {
            out.push(self.orderedNames[i].asStr())
            i += 1
        }
        out
    }

    /// Returns `true` if any shard contains `name`.
    public func contains(&self, name: &string) -> bool {
        self.tensorToShard.containsKey(name)
    }

    /// Looks up `TensorInfo` for `name` across all shards.
    public func info(&self, name: &string) -> Option<&TensorInfo> {
        let sIdx = *self.tensorToShard.get(name)?
        self.shards[sIdx].info(name)
    }

    /// Borrows a zero-copy `TensorView` from the shard owning `name`.
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>> {
        let sIdx = match self.tensorToShard.get(name) {
            Some(idx) => *idx
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found in checkpoint")))
        }
        self.shards[sIdx].tensor(name)
    }
}

// --- Sharded checkpoint writer ---

/// Configuration for `serializeShardedToDirBlocking`.
@derive(Clone, Debug)
public struct ShardOptions {
    maxShardSize: uint64
    prefix: string
}

implement ShardOptions {
    /// Creates default shard options (`5 GiB` max shard size, prefix `"model"`).
    public func new() -> ShardOptions {
        ShardOptions {
            maxShardSize: DEFAULT_MAX_SHARD_SIZE,
            prefix: String.from("model"),
        }
    }

    /// Sets the target maximum payload bytes per shard (a single tensor larger
    /// than `bytes` is placed alone in its own shard).
    public func withMaxShardSize(var self, bytes: uint64) -> ShardOptions {
        self.maxShardSize = if bytes == 0 { 1 } else { bytes }
        self
    }

    /// Sets the filename prefix (e.g. `"model"` -> `"model-00001-of-00004.safetensors"`
    /// and `"model.safetensors.index.json"`).
    public func withPrefix(var self, prefix: &string) -> ShardOptions {
        self.prefix = String.from(prefix)
        self
    }
}

struct SerIndexMeta {
    totalSize: uint64
}

implement Serialize for SerIndexMeta {
    func serialize<S: Serializer>(&self, serializer: S) -> StdResult<S.Ok, S.Error> {
        var st = serializer.serializeStruct("IndexMetadata", 1)?
        st.serializeField("total_size", &self.totalSize)?
        st.end()
    }
}

struct SerShardedIndex<a> {
    totalSize: uint64
    weightMap: &a [(string, string)]
}

implement<a> Serialize for SerShardedIndex<a> {
    func serialize<S: Serializer>(&self, serializer: S) -> StdResult<S.Ok, S.Error> {
        var st = serializer.serializeStruct("ShardedIndex", 2)?
        let meta = SerIndexMeta { totalSize: self.totalSize }
        st.serializeField("metadata", &meta)?
        let wm = SerStringPairs { pairs: self.weightMap }
        st.serializeField("weight_map", &wm)?
        st.end()
    }
}

/// Writes `tensors` into `dir`, splitting across shards of at most
/// `opts.maxShardSize` bytes and emitting `<prefix>.safetensors.index.json`.
public func serializeShardedToDirBlocking<V: View>(
    dir: &string,
    tensors: &[(&string, &V)],
    metadata: Option<&HashMap<string, string>>,
    opts: &ShardOptions,
) -> Result<ShardedIndex> {
    if let Err(e) = createDirAllBlocking(dir) {
        return Err(Error.fromIo(e))
    }

    // Validate uniqueness and byte sizes up front.
    var seen: HashMap<string, bool> = HashMap.withCapacity(tensors.len())
    var totalSize: uint64 = 0
    var i: uint = 0
    while i < tensors.len() {
        let name = String.from(tensors[i].0)
        if seen.containsKey(&name) {
            return Err(Error.new(ErrorKind.DuplicateTensorName, format("duplicate tensor name `{name}`")))
        }
        seen.insert(name, true)
        let v = tensors[i].1
        let expected = v.dtype().checkedByteLen(v.shape())?
        if v.dataLen() != expected {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format("tensor `{}` length {} != expected {expected}", tensors[i].0, v.dataLen()),
            ))
        }
        totalSize += expected as uint64
        i += 1
    }

    // Partition tensor indices into shards respecting `maxShardSize`.
    var buckets: Vec<Vec<uint>> = Vec.new()
    var current: Vec<uint> = Vec.new()
    var currentBytes: uint64 = 0
    i = 0
    while i < tensors.len() {
        let sz = tensors[i].1.dataLen() as uint64
        if !current.isEmpty() && currentBytes + sz > opts.maxShardSize {
            buckets.push(current)
            current = Vec.new()
            currentBytes = 0
        }
        current.push(i)
        currentBytes += sz
        i += 1
    }
    if !current.isEmpty() || buckets.isEmpty() {
        buckets.push(current)
    }

    let numShards = buckets.len()
    let dirPath = Path.from(dir)
    var weightMapPairs: Vec<(string, string)> = Vec.withCapacity(tensors.len())
    var weightMap: HashMap<string, string> = HashMap.withCapacity(tensors.len())
    var shardFiles: Vec<string> = Vec.withCapacity(numShards)

    var sIdx: uint = 0
    while sIdx < numShards {
        let shardFilename = formatShardFilename(opts.prefix.asStr(), sIdx + 1, numShards)
        let shardPath = dirPath.join(shardFilename.asStr())
        var sliceItems: Vec<(&string, &V)> = Vec.withCapacity(buckets[sIdx].len())
        var j: uint = 0
        while j < buckets[sIdx].len() {
            let tidx = buckets[sIdx][j]
            sliceItems.push(tensors[tidx])
            let tname = String.from(tensors[tidx].0)
            weightMap.insert(tname.clone(), shardFilename.clone())
            weightMapPairs.push((tname, shardFilename.clone()))
            j += 1
        }
        serializeToFileBlocking(shardPath.asStr(), sliceItems.asSlice(), metadata)?
        shardFiles.push(shardFilename)
        sIdx += 1
    }

    sortStringPairs(&mut weightMapPairs)
    let serIdx = SerShardedIndex { totalSize, weightMap: weightMapPairs.asSlice() }
    let indexJson = match json.toStringPretty(&serIdx) {
        Ok(s) => s
        Err(e) => return Err(Error.new(ErrorKind.InvalidIndex, format("failed to encode sharded index JSON: {e}")))
    }
    let indexFilename = format("{}.safetensors.index.json", opts.prefix.asStr())
    let indexPath = dirPath.join(indexFilename.asStr())
    if let Err(e) = writeTextBlocking(indexPath.asStr(), indexJson.asStr()) {
        return Err(Error.fromIo(e))
    }

    Ok(ShardedIndex {
        totalSize: Some(totalSize),
        weightMap,
        shardFiles,
    })
}

func formatShardFilename(prefix: &string, index1: uint, total: uint) -> string {
    format("{prefix}-{:05}-of-{:05}.safetensors", index1, total)
}

func sortStrings(items: &mut Vec<string>) {
    let n = items.len()
    if n <= 1 { return }
    var start = n / 2
    while start > 0 {
        start -= 1
        siftDownStrings(items, start, n)
    }
    var end = n
    while end > 1 {
        end -= 1
        items.swap(0, end)
        siftDownStrings(items, 0, end)
    }
}

func siftDownStrings(items: &mut Vec<string>, var root: uint, end: uint) {
    loop {
        let left = 2 * root + 1
        if left >= end { break }
        var swapIdx = root
        if items[swapIdx].asStr() < items[left].asStr() { swapIdx = left }
        let right = left + 1
        if right < end && items[swapIdx].asStr() < items[right].asStr() { swapIdx = right }
        if swapIdx == root { break }
        items.swap(root, swapIdx)
        root = swapIdx
    }
}
