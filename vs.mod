name = "safetensors"
version = "0.1.0"
vertex = "0.3"

deps {
    serial = "*"
    json = "*"
}

defaultFeatures { "mmap" }

features {
    mmap {}
}
