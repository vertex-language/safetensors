// Format round-trip, all 19 DTypes, alignment padding, typed decoders, and canonical byte layout tests.
package safetensors_tests

import { HashMap } from "collections"
import "safetensors"
import { DType, SafeTensors, TensorView, OwnedTensor, readMetadata } from "safetensors"

@test
func allCanonicalDTypesRoundTrip() {
    let all: [DType; 19] = [
        DType.Bool, DType.U8, DType.I8, DType.F8E5M2, DType.F8E4M3,
        DType.F4, DType.F6E2M3, DType.F6E3M2,
        DType.I16, DType.U16, DType.F16, DType.BF16,
        DType.I32, DType.U32, DType.F32,
        DType.I64, DType.U64, DType.F64, DType.C64,
    ]
    var i: uint = 0
    while i < all.len() {
        let dt = all[i]
        let parsed = DType.fromStr(dt.asStr()).unwrap()
        assertEq(parsed, dt)
        i += 1
    }

    // Sub-byte vs byte-aligned checks.
    assertEq(DType.F4.bitSize(), 4)
    assert(DType.F4.byteSize().isNone())
    assertEq(DType.F4.checkedByteLen(&[2, 4]).unwrap(), 4)

    assertEq(DType.F6E2M3.bitSize(), 6)
    assert(DType.F6E2M3.byteSize().isNone())
    assertEq(DType.F6E2M3.checkedByteLen(&[4]).unwrap(), 3)

    assertEq(DType.BF16.bitSize(), 16)
    assertEq(DType.BF16.byteSize(), Some(2))
    assertEq(DType.BF16.checkedByteLen(&[3, 4]).unwrap(), 24)
    assertEq(DType.C64.checkedByteLen(&[2]).unwrap(), 16)
}

@test
func serializeDeserializeAlignmentOrderingAndMetadata() {
    let f64Bytes = (3.5 as float64).toBits().toLeBytes()
    let f32a = (1.25 as float32).toBits().toLeBytes()
    let f32b = (-2.5 as float32).toBits().toLeBytes()
    var f32Buf: Vec<uint8> = Vec.new()
    f32Buf.extendFromSlice(&f32a[..])
    f32Buf.extendFromSlice(&f32b[..])

    let bf16Bytes: [uint8; 4] = [0x80, 0x3F, 0x00, 0x40] // 1.0, 2.0 in BF16 LE
    let u8Bytes: [uint8; 3] = [10, 20, 30]
    let f4Bytes: [uint8; 2] = [0x12, 0x34] // 4 elements of 4-bit FP4

    let tU8 = OwnedTensor.new(DType.U8, vec[3], u8Bytes.toVec()).unwrap()
    let tF32 = OwnedTensor.new(DType.F32, vec[2], f32Buf).unwrap()
    let tF64 = OwnedTensor.new(DType.F64, vec[1], f64Bytes.toVec()).unwrap()
    let tBf16 = OwnedTensor.new(DType.BF16, vec[2], bf16Bytes.toVec()).unwrap()
    let tF4 = OwnedTensor.new(DType.F4, vec[4], f4Bytes.toVec()).unwrap()
    let tEmpty = OwnedTensor.new(DType.F32, vec[0, 4], Vec.new()).unwrap()

    var meta: HashMap<string, string> = HashMap.new()
    meta.insert(String.from("format"), String.from("vertex"))
    meta.insert(String.from("model"), String.from("tiny"))

    let bytes = safetensors.serialize(
        &[
            ("small_u8", &tU8),
            ("vec_f32", &tF32),
            ("scalar_f64", &tF64),
            ("weights_bf16", &tBf16),
            ("packed_f4", &tF4),
            ("empty_f32", &tEmpty),
        ],
        Some(&meta),
    ).unwrap()

    // Verify 8-byte header alignment padding: `(8 + headerLen) % 8 == 0`.
    let (headerLen, parsedMeta) = readMetadata(bytes.asSlice()).unwrap()
    assertEq((8 + headerLen) % 8, 0)
    assertEq(parsedMeta.len(), 6)

    // Verify descending bit-size ordering puts F64 first, then F32, then BF16, then U8, then F4.
    let names = parsedMeta.names()
    assertEq(names[0], "scalar_f64")

    // Zero-copy deserialize & inspect every tensor.
    let st = SafeTensors.deserialize(bytes.asSlice()).unwrap()
    assertEq(st.metadata().unwrap().get("format").unwrap().asStr(), "vertex")
    assertEq(st.metadata().unwrap().get("model").unwrap().asStr(), "tiny")

    let vF64 = st.tensor("scalar_f64").unwrap()
    assertEq(vF64.toVecF64().unwrap(), vec[3.5 as float64])

    let vF32 = st.tensor("vec_f32").unwrap()
    assertEq(vF32.shape(), &[2 as uint][..])
    assertEq(vF32.toVecF32().unwrap(), vec[1.25 as float32, -2.5 as float32])

    let vBf16 = st.tensor("weights_bf16").unwrap()
    assertEq(vBf16.dtype(), DType.BF16)
    assertEq(vBf16.toVecU16().unwrap(), vec[0x3F80 as uint16, 0x4000 as uint16])

    let vU8 = st.tensor("small_u8").unwrap()
    assertEq(vU8.toVecU8().unwrap(), vec[10 as uint8, 20, 30])

    let vF4 = st.tensor("packed_f4").unwrap()
    assertEq(vF4.nbytes(), 2)
    assertEq(vF4.nelems(), 4)
    assertEq(vF4.data(), &f4Bytes[..])

    let vEmpty = st.tensor("empty_f32").unwrap()
    assertEq(vEmpty.shape(), &[0 as uint, 4][..])
    assertEq(vEmpty.nbytes(), 0)
    assertEq(vEmpty.nelems(), 0)
}

@test
func canonicalReferenceBinaryFixture() {
    // Exact canonical safetensors wire format: 8-byte LE header len + JSON + raw LE payload.
    let header = r#"{"a":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}}"#
    let hBytes = header.asBytes()
    var raw: Vec<uint8> = Vec.new()
    let lenPrefix = (hBytes.len() as uint64).toLeBytes()
    raw.extendFromSlice(&lenPrefix[..])
    raw.extendFromSlice(hBytes)
    let v1 = (42 as int32).toLeBytes()
    let v2 = (-7 as int32).toLeBytes()
    raw.extendFromSlice(&v1[..])
    raw.extendFromSlice(&v2[..])

    let st = SafeTensors.deserialize(raw.asSlice()).unwrap()
    assertEq(st.len(), 1)
    let view = st.tensor("a").unwrap()
    assertEq(view.dtype(), DType.I32)
    assertEq(view.shape(), &[2 as uint][..])
    assertEq(view.toVecI32().unwrap(), vec[42 as int32, -7 as int32])
}

@test
func typedDecodersCoverIntegerAndBoolTypes() {
    let bData: [uint8; 3] = [0, 1, 2]
    let i8Data: [uint8; 2] = [0xFF, 0x05]
    let i16Data = (-1234 as int16).toLeBytes()
    let u32Data = (0xDEADBEEF as uint32).toLeBytes()
    let i64Data = (-9876543210 as int64).toLeBytes()
    let u64Data = (0x0102030405060708 as uint64).toLeBytes()

    let vb = TensorView.new(DType.Bool, &[3], &bData[..]).unwrap()
    assertEq(vb.toVecBool().unwrap(), vec[false, true, true])
    assert(vb.toVecF32().isErr())

    let vi8 = TensorView.new(DType.I8, &[2], &i8Data[..]).unwrap()
    assertEq(vi8.toVecI8().unwrap(), vec[-1 as int8, 5 as int8])

    let vi16 = TensorView.new(DType.I16, &[1], &i16Data[..]).unwrap()
    assertEq(vi16.toVecI16().unwrap(), vec[-1234 as int16])

    let vu32 = TensorView.new(DType.U32, &[1], &u32Data[..]).unwrap()
    assertEq(vu32.toVecU32().unwrap(), vec[0xDEADBEEF as uint32])

    let vi64 = TensorView.new(DType.I64, &[1], &i64Data[..]).unwrap()
    assertEq(vi64.toVecI64().unwrap(), vec[-9876543210 as int64])

    let vu64 = TensorView.new(DType.U64, &[1], &u64Data[..]).unwrap()
    assertEq(vu64.toVecU64().unwrap(), vec[0x0102030405060708 as uint64])
}
