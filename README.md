# safetensors

Safe, zero-copy `.safetensors` reader, writer, and sharded checkpoint loader for [Vertex](https://github.com/vertex-language/vertex), with strict header and offset validation and zero GPU runtime dependencies.

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `safetensors` to your module:

```bash
vertex add safetensors
```

## Usage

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

Or add `safetensors` manually in `vs.mod`:

```pkl
deps {
    safetensors = "*"
}
```

### Features

- `mmap` *(default)* — enables zero-copy memory-mapped `MmapFile` and unified `Checkpoint` loading via `std/fs.Mmap`. Disable with `--no-default-features` for buffer-only and `LazyFile` streaming builds.

### Opening Single or Sharded Checkpoints

`Checkpoint.openBlocking` opens a single `.safetensors` file, a `model.safetensors.index.json`, or a directory containing either:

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

## Examples

```bash
vertex run ./examples/inspect -- path/to/model.safetensors
```

## Testing

```bash
vertex test
```

## License

MIT — see [LICENSE](LICENSE).
