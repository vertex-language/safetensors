# safetensors

Safe, zero-copy `.safetensors` reader, writer, and sharded checkpoint loader for Vertex.

Implements the `.safetensors` file format specification with strict header and offset validation, zero-copy buffer and memory-mapped reading, streaming file I/O, and multi-shard `model.safetensors.index.json` support — with zero GPU or tensor-runtime dependencies.

## Installation

Add `safetensors` to your `vs.mod`:

```text
require safetensors git https://github.com/vertex-language/safetensors
```

Or with the CLI:

```bash
vertex add safetensors --git https://github.com/vertex-language/safetensors
```

### Features

- `mmap` *(default)* — enables zero-copy memory-mapped `MmapFile` and unified `Checkpoint` loading via `std/fs.Mmap`. Disable with `--no-default-features` for buffer-only and `LazyFile` streaming builds.

## Examples

### Zero-Copy Buffer Deserialization

Parse any in-memory `&[uint8]` slice with full header, dtype, shape, and offset validation:

```vertex
import "safetensors"
import { SafeTensors } from "safetensors"

func inspectBuffer(bytes: &[uint8]) -> safetensors.Result<()> {
    let st = SafeTensors.deserialize(bytes)?

    if let Some(meta) = st.metadata() {
        if let Some(fmt) = meta.get("format") {
            println("format: {fmt}")
        }
    }

    for name in st.names() {
        let view = st.tensor(name)?
        println("{name}: {} {:?} ({} bytes)", view.dtype().asStr(), view.shape(), view.nbytes())
    }
    Ok(())
}
```

### Opening Single or Sharded Checkpoints

`Checkpoint.openBlocking` transparently opens a single `.safetensors` file, a `model.safetensors.index.json`, or a directory containing either:

```vertex
import "safetensors"
import { Checkpoint } from "safetensors"

func inspectCheckpoint(path: &string) -> safetensors.Result<()> {
    let ckpt = Checkpoint.openBlocking(path)?
    println("loaded {} tensors across {} shard(s)", ckpt.len(), ckpt.shardCount())

    let emb = ckpt.tensor("model.embed_tokens.weight")?
    println("embed_tokens: {} {:?} ({} bytes)", emb.dtype().asStr(), emb.shape(), emb.nbytes())
    Ok(())
}
```

### Writing Single and Sharded Checkpoints

Serialize directly to disk with 8-byte aligned headers, or split large checkpoints into shards with an automatic `model.safetensors.index.json`:

```vertex
import { HashMap } from "collections"
import "safetensors"
import { DType, TensorView, ShardOptions } from "safetensors"

func saveCheckpoint(weights: &[uint8], bias: &[uint8]) -> safetensors.Result<()> {
    let w = TensorView.new(DType.BF16, &[4096, 4096], weights)?
    let b = TensorView.new(DType.F32, &[4096], bias)?

    var meta: HashMap<string, string> = HashMap.new()
    meta.insert(String.from("format"), String.from("vertex"))

    safetensors.serializeToFileBlocking(
        "model.safetensors",
        &[("linear.weight", &w), ("linear.bias", &b)],
        Some(&meta),
    )?

    let opts = ShardOptions.new()
        .withMaxShardSize(5 * 1024 * 1024 * 1024)
        .withPrefix("model")
    let _index = safetensors.serializeShardedToDirBlocking(
        "./out-checkpoint",
        &[("linear.weight", &w), ("linear.bias", &b)],
        Some(&meta),
        &opts,
    )?
    Ok(())
}
```

## Runnable Example

```bash
vertex run ./examples/inspect -- path/to/model.safetensors
```

## License

MIT — see [LICENSE](LICENSE).
