/// CLI inspector for single and sharded `.safetensors` checkpoints.
///
/// Usage:
///   vertex run ./examples/inspect -- path/to/model.safetensors
///   vertex run ./examples/inspect -- path/to/checkpoint-dir
package main

import "env"
import "process"
import "safetensors"
@cfg(feature = "mmap")
import { Checkpoint } from "safetensors"
@cfg(not(feature = "mmap"))
import { LazyFile } from "safetensors"

@cfg(feature = "mmap")
func inspectPath(path: &string) raises safetensors.Error {
    let ckpt = Checkpoint.openBlocking(path)?
    var totalBytes: uint64 = 0
    var totalElems: uint64 = 0
    println("checkpoint: {path} ({} tensor(s), {} shard(s))", ckpt.len(), ckpt.shardCount())
    for name in ckpt.names() {
        let info = ckpt.info(name).unwrap()
        totalBytes += info.nbytes() as uint64
        totalElems += info.nelems() as uint64
        println("  {name}: {} {:?} ({} bytes)", info.dtype.asStr(), info.shape.asSlice(), info.nbytes())
    }
    println("total: {totalElems} elements, {totalBytes} bytes")
}

@cfg(not(feature = "mmap"))
func inspectPath(path: &string) raises safetensors.Error {
    let file = LazyFile.openBlocking(path)?
    var totalBytes: uint64 = 0
    var totalElems: uint64 = 0
    println("file: {path} ({} tensor(s))", file.len())
    for name in file.names() {
        let info = file.info(name).unwrap()
        totalBytes += info.nbytes() as uint64
        totalElems += info.nelems() as uint64
        println("  {name}: {} {:?} ({} bytes)", info.dtype.asStr(), info.shape.asSlice(), info.nbytes())
    }
    println("total: {totalElems} elements, {totalBytes} bytes")
}

func main() {
    let args = env.args()
    if args.len() < 2 {
        eprintln("usage: inspect <file.safetensors | index.json | checkpoint-dir>")
        process.exit(1)
    }
    let path = args[1].asStr()
    try { inspectPath(path)? } except e {
        eprintln("error opening `{path}`: {e}")
        process.exit(1)
    }
}
