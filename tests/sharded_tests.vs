// Sharded index parsing, path-traversal security checks, sharded writer, and unified Checkpoint tests.
package safetensors_tests

import "env"
import { createDirAllBlocking, removeDirAllBlocking } from "fs"
import "process"
import "safetensors"
import { DType, ErrorKind, OwnedTensor, ShardedIndex, ShardOptions } from "safetensors"
@cfg(feature = "mmap")
import { Checkpoint } from "safetensors"

@test
func shardedIndexRejectsUnsafeShardPaths() {
    let bad1 = r#"{"weight_map":{"a":"../secret.safetensors"}}"#
    assertEq(ShardedIndex.fromStr(bad1).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    let bad2 = r#"{"weight_map":{"a":"/etc/passwd"}}"#
    assertEq(ShardedIndex.fromStr(bad2).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    let bad3 = r#"{"weight_map":{"a":"sub/../escape.safetensors"}}"#
    assertEq(ShardedIndex.fromStr(bad3).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    let bad4 = r#"{"weight_map":{"a":"sub\\file.safetensors"}}"#
    assertEq(ShardedIndex.fromStr(bad4).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    let bad5 = r#"{"weight_map":{"a":"C:file.safetensors"}}"#
    assertEq(ShardedIndex.fromStr(bad5).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    let bad6 = r#"{"weight_map":{"a":""}}"#
    assertEq(ShardedIndex.fromStr(bad6).unwrapErr().kind(), ErrorKind.UnsafeShardPath)

    // Valid index with integer total_size.
    let good = r#"{"metadata":{"total_size":128},"weight_map":{"w1":"model-00001-of-00002.safetensors","w2":"model-00002-of-00002.safetensors"}}"#
    let idx = ShardedIndex.fromStr(good).unwrap()
    assertEq(idx.totalSize(), Some(128 as uint64))
    assertEq(idx.shardFor("w1").unwrap(), "model-00001-of-00002.safetensors")
    assertEq(idx.shardFiles().len(), 2)
}

@test
func shardedWriterSplitsIntoMultipleShards() {
    let dir = env.tempDir().join(format("vertex-st-sharded-{}-write", process.id()).asStr())
    let _ = removeDirAllBlocking(dir.asStr())

    let t1 = OwnedTensor.new(DType.U8, vec[16], vec[1 as uint8; 16]).unwrap()
    let t2 = OwnedTensor.new(DType.U8, vec[16], vec[2 as uint8; 16]).unwrap()
    let t3 = OwnedTensor.new(DType.U8, vec[16], vec[3 as uint8; 16]).unwrap()

    // Max 20 bytes per shard -> forces 3 separate shards.
    let opts = ShardOptions.new().withMaxShardSize(20).withPrefix("model")
    let idx = safetensors.serializeShardedToDirBlocking(
        dir.asStr(),
        &[("layer.0", &t1), ("layer.1", &t2), ("layer.2", &t3)],
        None,
        &opts,
    ).unwrap()

    assertEq(idx.totalSize(), Some(48 as uint64))
    assertEq(idx.shardFiles().len(), 3)
    assertEq(idx.shardFor("layer.0").unwrap(), "model-00001-of-00003.safetensors")
    assertEq(idx.shardFor("layer.2").unwrap(), "model-00003-of-00003.safetensors")

    let reloaded = ShardedIndex.fromFileBlocking(dir.join("model.safetensors.index.json").asStr()).unwrap()
    assertEq(reloaded.totalSize(), Some(48 as uint64))
    assertEq(reloaded.shardFiles().len(), 3)

    let _ = removeDirAllBlocking(dir.asStr())
}

@cfg(feature = "mmap")
@test
func checkpointOpensShardedDirIndexAndSingleFile() {
    let base = env.tempDir().join(format("vertex-st-ckpt-{}", process.id()).asStr())
    let _ = removeDirAllBlocking(base.asStr())

    let shardedDir = base.join("sharded")
    let singleDir = base.join("single")

    let t1 = OwnedTensor.new(DType.U8, vec[12], vec[11 as uint8; 12]).unwrap()
    let t2 = OwnedTensor.new(DType.U8, vec[12], vec[22 as uint8; 12]).unwrap()
    let t3 = OwnedTensor.new(DType.U8, vec[12], vec[33 as uint8; 12]).unwrap()

    let opts = ShardOptions.new().withMaxShardSize(20)
    let _ = safetensors.serializeShardedToDirBlocking(
        shardedDir.asStr(),
        &[("a", &t1), ("b", &t2), ("c", &t3)],
        None,
        &opts,
    ).unwrap()

    // 1. Open sharded directory directly.
    let ckptDir = Checkpoint.openBlocking(shardedDir.asStr()).unwrap()
    assertEq(ckptDir.shardCount(), 3)
    assertEq(ckptDir.len(), 3)
    assertEq(ckptDir.tensor("a").unwrap().data(), &[11 as uint8; 12][..])
    assertEq(ckptDir.tensor("b").unwrap().data(), &[22 as uint8; 12][..])
    assertEq(ckptDir.tensor("c").unwrap().data(), &[33 as uint8; 12][..])

    // 2. Open via explicit `model.safetensors.index.json` path.
    let indexPath = shardedDir.join("model.safetensors.index.json")
    let ckptIdx = Checkpoint.openBlocking(indexPath.asStr()).unwrap()
    assertEq(ckptIdx.shardCount(), 3)
    assertEq(ckptIdx.tensor("c").unwrap().data(), &[33 as uint8; 12][..])

    // 3. Single `model.safetensors` inside a directory & direct file path.
    let _ = createDirAllBlocking(singleDir.asStr())
    let singleFile = singleDir.join("model.safetensors")
    safetensors.serializeToFileBlocking(singleFile.asStr(), &[("only", &t1)], None).unwrap()

    let ckptSingleDir = Checkpoint.openBlocking(singleDir.asStr()).unwrap()
    assertEq(ckptSingleDir.shardCount(), 1)
    assertEq(ckptSingleDir.tensor("only").unwrap().data(), &[11 as uint8; 12][..])

    let ckptSingleFile = Checkpoint.openBlocking(singleFile.asStr()).unwrap()
    assertEq(ckptSingleFile.shardCount(), 1)
    assertEq(ckptSingleFile.tensor("only").unwrap().data(), &[11 as uint8; 12][..])

    let _ = removeDirAllBlocking(base.asStr())
}
