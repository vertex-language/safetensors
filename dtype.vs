/// Canonical Safetensors element data types (`DType`).
package safetensors

/// Every canonical data type defined by the Safetensors specification.
@derive(Clone, Copy, PartialEq, Eq, Hash, Debug)
public enum DType {
    Bool
    U8
    I8
    F8E5M2
    F8E4M3
    F4
    F6E2M3
    F6E3M2
    I16
    U16
    F16
    BF16
    I32
    U32
    F32
    I64
    U64
    F64
    C64
}

implement DType {
    /// Returns the canonical Safetensors JSON string tag (e.g. `"BF16"`, `"F32"`).
    public func asStr(&self) -> &static string {
        match *self {
            DType.Bool => "BOOL"
            DType.U8 => "U8"
            DType.I8 => "I8"
            DType.F8E5M2 => "F8_E5M2"
            DType.F8E4M3 => "F8_E4M3"
            DType.F4 => "F4"
            DType.F6E2M3 => "F6_E2M3"
            DType.F6E3M2 => "F6_E3M2"
            DType.I16 => "I16"
            DType.U16 => "U16"
            DType.F16 => "F16"
            DType.BF16 => "BF16"
            DType.I32 => "I32"
            DType.U32 => "U32"
            DType.F32 => "F32"
            DType.I64 => "I64"
            DType.U64 => "U64"
            DType.F64 => "F64"
            DType.C64 => "C64"
        }
    }

    /// Parses a canonical Safetensors dtype string (case-sensitive per spec).
    public func fromStr(s: &string) -> Result<DType> {
        match s {
            "BOOL" => Ok(DType.Bool)
            "U8" => Ok(DType.U8)
            "I8" => Ok(DType.I8)
            "F8_E5M2" => Ok(DType.F8E5M2)
            "F8_E4M3" => Ok(DType.F8E4M3)
            "F4" => Ok(DType.F4)
            "F6_E2M3" => Ok(DType.F6E2M3)
            "F6_E3M2" => Ok(DType.F6E3M2)
            "I16" => Ok(DType.I16)
            "U16" => Ok(DType.U16)
            "F16" => Ok(DType.F16)
            "BF16" => Ok(DType.BF16)
            "I32" => Ok(DType.I32)
            "U32" => Ok(DType.U32)
            "F32" => Ok(DType.F32)
            "I64" => Ok(DType.I64)
            "U64" => Ok(DType.U64)
            "F64" => Ok(DType.F64)
            "C64" => Ok(DType.C64)
            _ => Err(Error.new(ErrorKind.InvalidDType, format("unknown safetensors dtype `{s}`")))
        }
    }

    /// Returns the size of a single element in bits (4, 6, 8, 16, 32, or 64).
    public func bitSize(&self) -> uint {
        match *self {
            DType.F4 => 4
            DType.F6E2M3 | DType.F6E3M2 => 6
            DType.Bool | DType.U8 | DType.I8 | DType.F8E5M2 | DType.F8E4M3 => 8
            DType.I16 | DType.U16 | DType.F16 | DType.BF16 => 16
            DType.I32 | DType.U32 | DType.F32 => 32
            DType.I64 | DType.U64 | DType.F64 | DType.C64 => 64
        }
    }

    /// Returns the size of a single element in bytes, or `None` for sub-byte
    /// packed types (`F4`, `F6_E2M3`, `F6_E3M2`).
    public func byteSize(&self) -> Option<uint> {
        let bits = self.bitSize()
        if bits % 8 == 0 {
            Some(bits / 8)
        } else {
            None
        }
    }

    /// Computes total element count for `shape` using checked arithmetic.
    public func checkedNelems(shape: &[uint]) -> Result<uint> {
        var total: uint = 1
        var i: uint = 0
        while i < shape.len() {
            match total.checkedMul(shape[i]) {
                Some(n) => { total = n }
                None => return Err(Error.new(ErrorKind.ShapeOverflow, String.from("tensor shape element count overflow")))
            }
            i += 1
        }
        Ok(total)
    }

    /// Computes the exact payload byte length for a tensor of this `DType` and
    /// `shape`, rejecting arithmetic overflow or non-byte-aligned sub-byte shapes.
    public func checkedByteLen(&self, shape: &[uint]) -> Result<uint> {
        let nelems = DType.checkedNelems(shape)?
        let bits = self.bitSize()
        if bits % 8 == 0 {
            let bpe = bits / 8
            match nelems.checkedMul(bpe) {
                Some(n) => Ok(n)
                None => Err(Error.new(ErrorKind.ShapeOverflow, String.from("tensor byte length overflow")))
            }
        } else {
            match nelems.checkedMul(bits) {
                Some(totalBits) => {
                    if totalBits % 8 != 0 {
                        return Err(Error.new(
                            ErrorKind.TensorInvalidInfo,
                            format("sub-byte dtype {} with {} elements is not byte-aligned ({} bits)", self.asStr(), nelems, totalBits),
                        ))
                    }
                    Ok(totalBits / 8)
                }
                None => Err(Error.new(ErrorKind.ShapeOverflow, String.from("tensor bit length overflow")))
            }
        }
    }
}
