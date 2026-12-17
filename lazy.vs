/// Header-only / streaming `.safetensors` file reader (`LazyFile`).
///
/// Opens multi-gigabyte files by reading only the JSON header (<1 ms) and
/// streams individual tensors on demand via `seek` + `read`, without mapping
/// or loading the full file into memory.
package safetensors

import { HashMap } from "collections"
import { File } from "fs"
import { SeekFrom } from "io"

/// Streaming file reader for `.safetensors` that loads tensors on demand.
public struct LazyFile {
    file: File
    metadata: Metadata
    dataStart: uint64
}

implement LazyFile {
    /// Opens `path`, reads and validates only the JSON header against the file
    /// length, and keeps the file handle ready for on-demand tensor reads.
    public func openBlocking(path: &string) -> Result<LazyFile> {
        var file = match File.openBlocking(path) {
            Ok(f) => f
            Err(e) => return Err(Error.fromIo(e))
        }
        let fileMeta = match file.metadataBlocking() {
            Ok(m) => m
            Err(e) => return Err(Error.fromIo(e))
        }
        let totalLen = fileMeta.len()
        if totalLen < 8 {
            return Err(Error.new(
                ErrorKind.HeaderTooSmall,
                format("safetensors file `{path}` is too small ({totalLen} bytes; minimum is 8)"),
            ))
        }
        var prefix: [uint8; 8] = [0; 8]
        readExactBlocking(&mut file, &mut prefix[..])?
        let headerLen = parseHeaderLen(&prefix[..], totalLen)?
        var headerBytes = vec[0 as uint8; headerLen]
        readExactBlocking(&mut file, headerBytes.asMutSlice())?
        let dataStart = 8 + (headerLen as uint64)
        let dataLen = totalLen - dataStart
        let metadata = parseAndValidateHeader(headerBytes.asSlice(), dataLen)?
        Ok(LazyFile { file, metadata, dataStart })
    }

    public func metadata(&self) -> Option<&HashMap<string, string>> {
        self.metadata.metadata()
    }

    public func header(&self) -> &Metadata {
        &self.metadata
    }

    public func info(&self, name: &string) -> Option<&TensorInfo> {
        self.metadata.info(name)
    }

    public func names(&self) -> Vec<&string> {
        self.metadata.names()
    }

    public func contains(&self, name: &string) -> bool {
        self.metadata.contains(name)
    }

    public func len(&self) -> uint { self.metadata.len() }

    public func isEmpty(&self) -> bool { self.metadata.isEmpty() }

    /// Streams raw bytes for `name` directly into `dst`.
    ///
    /// `dst.len()` must equal `info.nbytes()`.
    public func readTensorIntoBlocking(&mut self, name: &string, dst: &mut [uint8]) -> Result<()> {
        let info = match self.metadata.info(name) {
            Some(i) => i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        let expected = info.nbytes()
        if dst.len() != expected {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format("destination buffer has {} bytes, expected {expected} bytes for tensor `{name}`", dst.len()),
            ))
        }
        if expected == 0 {
            return Ok(())
        }
        let pos = self.dataStart + (info.dataOffsets.0 as uint64)
        match self.file.seekBlocking(SeekFrom.Start(pos)) {
            Ok(_) => {}
            Err(e) => return Err(Error.fromIo(e))
        }
        readExactBlocking(&mut self.file, dst)
    }

    /// Reads a single tensor into a newly allocated `OwnedTensor`.
    public func readTensorBlocking(&mut self, name: &string) -> Result<OwnedTensor> {
        let info = match self.metadata.info(name) {
            Some(i) => i.clone()
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        var buf = vec[0 as uint8; info.nbytes()]
        self.readTensorIntoBlocking(name, buf.asMutSlice())?
        Ok(OwnedTensor.fromValidated(info.dtype, info.shape, buf))
    }
}
