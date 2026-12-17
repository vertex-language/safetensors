/// Zero-copy memory-mapped `.safetensors` file reader (`MmapFile`).
package safetensors

@cfg(feature = "mmap")
import { HashMap } from "collections"
@cfg(feature = "mmap")
import { Mmap } from "fs"

/// Memory-mapped `.safetensors` file backed by `std/fs.Mmap`.
///
/// Maps multi-gigabyte files into virtual memory without copying payloads into
/// heap RAM; pages are faulted in by the OS only when accessed.
@cfg(feature = "mmap")
@derive(Debug)
public struct MmapFile {
    mmap: Mmap
    metadata: Metadata
    dataStart: uint
}

@cfg(feature = "mmap")
implement MmapFile {
    /// Opens and memory-maps `path`, validating the header and all tensor offsets.
    ///
    /// Callers must ensure the underlying file is not modified in place while
    /// the `MmapFile` is live.
    public func openBlocking(path: &string) -> Result<MmapFile> {
        let mmap = match Mmap.openPathBlocking(path) {
            Ok(m) => m
            Err(e) => return Err(Error.fromIo(e))
        }
        let (headerLen, metadata) = readMetadata(mmap.asBytes())?
        Ok(MmapFile {
            mmap,
            metadata,
            dataStart: 8 + headerLen,
        })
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

    /// Borrows a zero-copy `TensorView` pointing directly into the mapped pages.
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>> {
        let info = match self.metadata.info(name) {
            Some(i) => i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        let all = self.mmap.asBytes()
        let start = self.dataStart + info.dataOffsets.0
        let end = self.dataStart + info.dataOffsets.1
        Ok(TensorView.fromValidated(info.dtype, info.shape.clone(), &all[start..end]))
    }

    /// Borrows all `(name, TensorView)` pairs in offset order.
    public func tensors<a>(&a self) -> Vec<(&a string, TensorView<a>)> {
        let names = self.metadata.names()
        let all = self.mmap.asBytes()
        var out: Vec<(&a string, TensorView<a>)> = Vec.withCapacity(names.len())
        var i: uint = 0
        while i < names.len() {
            let name = names[i]
            let info = self.metadata.info(name).unwrap()
            let start = self.dataStart + info.dataOffsets.0
            let end = self.dataStart + info.dataOffsets.1
            out.push((name, TensorView.fromValidated(info.dtype, info.shape.clone(), &all[start..end])))
            i += 1
        }
        out
    }
}
