// File-level tests: atomic serializeToFileBlocking, readFileMetadataBlocking, LazyFile, and MmapFile.
package safetensors_tests

import "env"
import { removeFileBlocking, readBytesBlocking } from "fs"
import "process"
import "safetensors"
import { DType, ErrorKind, OwnedTensor, SafeTensors, LazyFile, readFileMetadataBlocking } from "safetensors"
@cfg(feature = "mmap")
import { MmapFile } from "safetensors"

@test
func lazyFileAndFileMetadataMatchBuffer() {
    let dir = env.tempDir()
    let pid = process.id()
    let path = dir.join(format("vertex-st-file-test-{pid}.safetensors").asStr())

    let t1 = OwnedTensor.new(DType.U8, vec[5], vec[1, 2, 3, 4, 5]).unwrap()
    let f32a = (42.5 as float32).toBits().toLeBytes()
    let f32b = (-0.25 as float32).toBits().toLeBytes()
    var f32Bytes: Vec<uint8> = Vec.new()
    f32Bytes.extendFromSlice(&f32a[..])
    f32Bytes.extendFromSlice(&f32b[..])
    let t2 = OwnedTensor.new(DType.F32, vec[2], f32Bytes).unwrap()
    let tEmpty = OwnedTensor.new(DType.BF16, vec[0], Vec.new()).unwrap()

    safetensors.serializeToFileBlocking(
        path.asStr(),
        &[("u8_arr", &t1), ("f32_arr", &t2), ("empty_bf16", &tEmpty)],
        None,
    ).unwrap()

    // Header-only metadata read.
    let meta = readFileMetadataBlocking(path.asStr()).unwrap()
    assertEq(meta.len(), 3)
    assert(meta.contains("f32_arr"))

    // Compare against full buffer deserialize.
    let rawFile = readBytesBlocking(path.asStr()).unwrap()
    let st = SafeTensors.deserialize(rawFile.asSlice()).unwrap()

    // Streaming LazyFile reads.
    var lazy = LazyFile.openBlocking(path.asStr()).unwrap()
    assertEq(lazy.len(), 3)
    let loaded1 = lazy.readTensorBlocking("u8_arr").unwrap()
    assertEq(loaded1.data(), st.tensor("u8_arr").unwrap().data())

    var dst = vec[0 as uint8; 8]
    lazy.readTensorIntoBlocking("f32_arr", dst.asMutSlice()).unwrap()
    assertEq(dst.asSlice(), st.tensor("f32_arr").unwrap().data())

    // Empty tensor read succeeds without seeking error.
    let loadedEmpty = lazy.readTensorBlocking("empty_bf16").unwrap()
    assertEq(loadedEmpty.nbytes(), 0)

    // Wrong buffer size fails cleanly.
    var wrongDst = vec[0 as uint8; 4]
    assertEq(
        lazy.readTensorIntoBlocking("f32_arr", wrongDst.asMutSlice()).unwrapErr().kind(),
        ErrorKind.TensorInvalidInfo,
    )
    assertEq(lazy.readTensorBlocking("missing").unwrapErr().kind(), ErrorKind.TensorNotFound)

    let _ = removeFileBlocking(path.asStr())
}

@cfg(feature = "mmap")
@test
func mmapFileZeroCopyMatchesBuffer() {
    let dir = env.tempDir()
    let pid = process.id()
    let path = dir.join(format("vertex-st-mmap-test-{pid}.safetensors").asStr())

    var payload: Vec<uint8> = Vec.withCapacity(4096)
    var i: uint = 0
    while i < 4096 {
        payload.push((i % 251) as uint8)
        i += 1
    }
    let t = OwnedTensor.new(DType.U8, vec[64, 64], payload.clone()).unwrap()
    safetensors.serializeToFileBlocking(path.asStr(), &[("matrix", &t)], None).unwrap()

    let mf = MmapFile.openBlocking(path.asStr()).unwrap()
    assertEq(mf.len(), 1)
    let view = mf.tensor("matrix").unwrap()
    assertEq(view.shape(), &[64 as uint, 64][..])
    assertEq(view.data(), payload.asSlice())

    let _ = removeFileBlocking(path.asStr())
}
