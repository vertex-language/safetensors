/// Zero-copy buffer reader (`SafeTensors<a>`) and header-only metadata helpers.
package safetensors

import { HashMap } from "collections"
import { File } from "fs"
import { BlockingReader } from "io"

/// Parses only the `.safetensors` header from `bytes` without copying any
/// tensor payloads, returning `(headerLen, Metadata)`.
///
/// The raw tensor data buffer begins at byte offset `8 + headerLen`.
public func readMetadata(bytes: &[uint8]) raises Error -> (uint, Metadata) {
    let totalLen = bytes.len() as uint64
    let headerLen = parseHeaderLen(bytes, totalLen)?
    let dataStart = 8 + headerLen
    let dataLen = totalLen - (dataStart as uint64)
    let meta = parseAndValidateHeader(&bytes[8..dataStart], dataLen)?
    (headerLen, meta)
}

/// Reads and validates only the header of a `.safetensors` file on disk
/// without loading or mapping tensor payloads.
public func readFileMetadataBlocking(path: &string) raises Error -> Metadata {
    var file = File.openBlocking(path)?
    let fileMeta = file.metadataBlocking()?
    let totalLen = fileMeta.len()
    if totalLen < 8 {
        raise Error.new(
            ErrorKind.HeaderTooSmall,
            format("safetensors file `{path}` is too small ({totalLen} bytes; minimum is 8)"),
        )
    }
    var prefix: [uint8; 8] = [0; 8]
    readExactBlocking(&mut file, &mut prefix[..])?
    let headerLen = parseHeaderLen(&prefix[..], totalLen)?
    var headerBytes = vec[0 as uint8; headerLen]
    readExactBlocking(&mut file, headerBytes.asMutSlice())?
    let dataLen = totalLen - 8 - (headerLen as uint64)
    parseAndValidateHeader(headerBytes.asSlice(), dataLen)?
}

internal func readExactBlocking<R: BlockingReader>(reader: &mut R, dst: &mut [uint8]) raises Error {
    var offset: uint = 0
    while offset < dst.len() {
        let n = reader.readBlocking(&mut dst[offset..])?
        if n == 0 {
            raise Error.new(
                ErrorKind.HeaderTooSmall,
                format("unexpected EOF after reading {offset} of {} bytes", dst.len()),
            )
        }
        offset += n
    }
}

/// Zero-copy reader over a borrowed `.safetensors` byte slice `&a [uint8]`.
@derive(Clone, Debug)
public struct SafeTensors<a> {
    metadata: Metadata
    data: &a [uint8]
}

implement<a> SafeTensors<a> {
    /// Parses and validates a `.safetensors` byte buffer with zero tensor copying.
    public func deserialize(bytes: &a [uint8]) raises Error -> SafeTensors<a> {
        let (headerLen, metadata) = readMetadata(bytes)?
        let dataStart = 8 + headerLen
        SafeTensors {
            metadata,
            data: &bytes[dataStart..],
        }
    }

    /// Optional `__metadata__` map from the file header.
    public func metadata(&self) -> Option<&HashMap<string, string>> {
        self.metadata.metadata()
    }

    /// Returns the full validated `Metadata` header.
    public func header(&self) -> &Metadata {
        &self.metadata
    }

    /// Looks up metadata for a single tensor by name.
    public func info(&self, name: &string) -> Option<&TensorInfo> {
        self.metadata.info(name)
    }

    /// Lists all tensor names (in offset order).
    public func names(&self) -> Vec<&string> {
        self.metadata.names()
    }

    /// Returns `true` if `name` is present.
    public func contains(&self, name: &string) -> bool {
        self.metadata.contains(name)
    }

    /// Number of tensors.
    public func len(&self) -> uint { self.metadata.len() }

    /// Returns `true` if there are zero tensors.
    public func isEmpty(&self) -> bool { self.metadata.isEmpty() }

    /// Returns a zero-copy `TensorView<a>` for `name`.
    public func tensor(&self, name: &string) raises Error -> TensorView<a> {
        let Some(info) = self.metadata.info(name) else { raise Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")) }
        let slice = &self.data[info.dataOffsets.0..info.dataOffsets.1]
        TensorView.fromValidated(info.dtype, info.shape.clone(), slice)
    }

    /// Returns all `(name, TensorView<a>)` pairs in offset order.
    public func tensors(&self) -> Vec<(&string, TensorView<a>)> {
        let names = self.metadata.names()
        var out: Vec<(&string, TensorView<a>)> = Vec.withCapacity(names.len())
        var i: uint = 0
        while i < names.len() {
            let name = names[i]
            let info = self.metadata.info(name).unwrap()
            let slice = &self.data[info.dataOffsets.0..info.dataOffsets.1]
            out.push((name, TensorView.fromValidated(info.dtype, info.shape.clone(), slice)))
            i += 1
        }
        out
    }
}
