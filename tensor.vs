/// Tensor view trait, zero-copy `TensorView<a>`, and `OwnedTensor`.
package safetensors

import { Cow } from "borrow"

/// Generic tensor interface implemented by types that can be serialized into
/// a `.safetensors` file (including `TensorView<a>`, `OwnedTensor`, and
/// external tensor types in downstream packages).
public trait View {
    func dtype(&self) -> DType
    func shape(&self) -> &[uint]
    func data<a>(&a self) -> Cow<a, [uint8]>
    func dataLen(&self) -> uint
}

/// Borrowed, zero-copy view of a single tensor's raw little-endian payload.
@derive(Clone, Debug)
public struct TensorView<a> {
    dtype: DType
    shape: Vec<uint>
    data: &a [uint8]
}

implement<a> TensorView<a> {
    /// Creates a validated `TensorView<a>`, verifying that `data.len()` matches
    /// `dtype.checkedByteLen(shape)`.
    public func new(dtype: DType, shape: &[uint], data: &a [uint8]) -> Result<TensorView<a>> {
        let expected = dtype.checkedByteLen(shape)?
        if data.len() != expected {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format(
                    "tensor byte length mismatch: expected {expected} bytes for {} {:?}, got {}",
                    dtype.asStr(),
                    shape,
                    data.len(),
                ),
            ))
        }
        var ownedShape: Vec<uint> = Vec.withCapacity(shape.len())
        ownedShape.extendFromSlice(shape)
        Ok(TensorView { dtype, shape: ownedShape, data })
    }

    internal func fromValidated(dtype: DType, shape: Vec<uint>, data: &a [uint8]) -> TensorView<a> {
        TensorView { dtype, shape, data }
    }

    public func dtype(&self) -> DType { self.dtype }
    public func shape(&self) -> &[uint] { self.shape.asSlice() }
    public func data(&self) -> &a [uint8] { self.data }
    public func nbytes(&self) -> uint { self.data.len() }

    public func nelems(&self) -> uint {
        DType.checkedNelems(self.shape.asSlice()).unwrapOr(0)
    }

    func expectDType(&self, expected: DType) -> Result<()> {
        if self.dtype != expected {
            return Err(Error.new(
                ErrorKind.InvalidDType,
                format("expected dtype {}, found {}", expected.asStr(), self.dtype.asStr()),
            ))
        }
        Ok(())
    }

    /// Decodes a `DType.Bool` tensor into `Vec<bool>`.
    public func toVecBool(&self) -> Result<Vec<bool>> {
        self.expectDType(DType.Bool)?
        var out: Vec<bool> = Vec.withCapacity(self.data.len())
        var i: uint = 0
        while i < self.data.len() {
            out.push(self.data[i] != 0)
            i += 1
        }
        Ok(out)
    }

    /// Copies a `DType.U8` tensor into `Vec<uint8>`.
    public func toVecU8(&self) -> Result<Vec<uint8>> {
        self.expectDType(DType.U8)?
        var out: Vec<uint8> = Vec.withCapacity(self.data.len())
        out.extendFromSlice(self.data)
        Ok(out)
    }

    /// Decodes a `DType.I8` tensor into `Vec<int8>`.
    public func toVecI8(&self) -> Result<Vec<int8>> {
        self.expectDType(DType.I8)?
        var out: Vec<int8> = Vec.withCapacity(self.data.len())
        var i: uint = 0
        while i < self.data.len() {
            out.push(self.data[i] as int8)
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.I16` tensor into `Vec<int16>`.
    public func toVecI16(&self) -> Result<Vec<int16>> {
        self.expectDType(DType.I16)?
        let n = self.data.len() / 2
        var out: Vec<int16> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 2
            out.push(int16.fromLeBytes([self.data[off], self.data[off + 1]]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian 16-bit tensor (`U16`, `F16`, or `BF16` raw bits)
    /// into `Vec<uint16>`.
    public func toVecU16(&self) -> Result<Vec<uint16>> {
        if self.dtype != DType.U16 && self.dtype != DType.F16 && self.dtype != DType.BF16 {
            return Err(Error.new(
                ErrorKind.InvalidDType,
                format("expected 16-bit dtype (U16, F16, or BF16), found {}", self.dtype.asStr()),
            ))
        }
        let n = self.data.len() / 2
        var out: Vec<uint16> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 2
            out.push(uint16.fromLeBytes([self.data[off], self.data[off + 1]]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.I32` tensor into `Vec<int32>`.
    public func toVecI32(&self) -> Result<Vec<int32>> {
        self.expectDType(DType.I32)?
        let n = self.data.len() / 4
        var out: Vec<int32> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 4
            out.push(int32.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
            ]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.U32` tensor into `Vec<uint32>`.
    public func toVecU32(&self) -> Result<Vec<uint32>> {
        self.expectDType(DType.U32)?
        let n = self.data.len() / 4
        var out: Vec<uint32> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 4
            out.push(uint32.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
            ]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.I64` tensor into `Vec<int64>`.
    public func toVecI64(&self) -> Result<Vec<int64>> {
        self.expectDType(DType.I64)?
        let n = self.data.len() / 8
        var out: Vec<int64> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 8
            out.push(int64.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
                self.data[off + 4], self.data[off + 5], self.data[off + 6], self.data[off + 7],
            ]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.U64` tensor into `Vec<uint64>`.
    public func toVecU64(&self) -> Result<Vec<uint64>> {
        self.expectDType(DType.U64)?
        let n = self.data.len() / 8
        var out: Vec<uint64> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 8
            out.push(uint64.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
                self.data[off + 4], self.data[off + 5], self.data[off + 6], self.data[off + 7],
            ]))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.F32` tensor into `Vec<float32>`.
    public func toVecF32(&self) -> Result<Vec<float32>> {
        self.expectDType(DType.F32)?
        let n = self.data.len() / 4
        var out: Vec<float32> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 4
            let bits = uint32.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
            ])
            out.push(float32.fromBits(bits))
            i += 1
        }
        Ok(out)
    }

    /// Decodes a little-endian `DType.F64` tensor into `Vec<float64>`.
    public func toVecF64(&self) -> Result<Vec<float64>> {
        self.expectDType(DType.F64)?
        let n = self.data.len() / 8
        var out: Vec<float64> = Vec.withCapacity(n)
        var i: uint = 0
        while i < n {
            let off = i * 8
            let bits = uint64.fromLeBytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
                self.data[off + 4], self.data[off + 5], self.data[off + 6], self.data[off + 7],
            ])
            out.push(float64.fromBits(bits))
            i += 1
        }
        Ok(out)
    }
}

implement<t> View for TensorView<t> {
    func dtype(&self) -> DType { self.dtype }
    func shape(&self) -> &[uint] { self.shape.asSlice() }
    func data<a>(&a self) -> Cow<a, [uint8]> { Cow.Borrowed(self.data) }
    func dataLen(&self) -> uint { self.data.len() }
}

/// Owned tensor buffer (returned by `LazyFile.readTensorBlocking` or constructed
/// directly for serialization).
@derive(Clone, Debug)
public struct OwnedTensor {
    dtype: DType
    shape: Vec<uint>
    data: Vec<uint8>
}

implement OwnedTensor {
    /// Creates a validated `OwnedTensor`, verifying `data.len()` matches
    /// `dtype.checkedByteLen(&shape)`.
    public func new(dtype: DType, shape: Vec<uint>, data: Vec<uint8>) -> Result<OwnedTensor> {
        let expected = dtype.checkedByteLen(shape.asSlice())?
        if data.len() != expected {
            return Err(Error.new(
                ErrorKind.TensorInvalidInfo,
                format(
                    "tensor byte length mismatch: expected {expected} bytes for {} {:?}, got {}",
                    dtype.asStr(),
                    shape.asSlice(),
                    data.len(),
                ),
            ))
        }
        Ok(OwnedTensor { dtype, shape, data })
    }

    internal func fromValidated(dtype: DType, shape: Vec<uint>, data: Vec<uint8>) -> OwnedTensor {
        OwnedTensor { dtype, shape, data }
    }

    /// Borrows this tensor as a zero-copy `TensorView`.
    public func asView<a>(&a self) -> TensorView<a> {
        TensorView.fromValidated(self.dtype, self.shape.clone(), self.data.asSlice())
    }

    public func dtype(&self) -> DType { self.dtype }
    public func shape(&self) -> &[uint] { self.shape.asSlice() }
    public func data(&self) -> &[uint8] { self.data.asSlice() }
    public func nbytes(&self) -> uint { self.data.len() }
    public func nelems(&self) -> uint { DType.checkedNelems(self.shape.asSlice()).unwrapOr(0) }
    public func intoData(self) -> Vec<uint8> { self.data }
}

implement View for OwnedTensor {
    func dtype(&self) -> DType { self.dtype }
    func shape(&self) -> &[uint] { self.shape.asSlice() }
    func data<a>(&a self) -> Cow<a, [uint8]> { Cow.Borrowed(self.data.asSlice()) }
    func dataLen(&self) -> uint { self.data.len() }
}
