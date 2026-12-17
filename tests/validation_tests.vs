// Security & malformed-input validation tests for safetensors.
package safetensors_tests

import "safetensors"
import { DType, ErrorKind, MAX_HEADER_SIZE, SafeTensors, OwnedTensor } from "safetensors"

func makeRaw(header: &string, dataLen: uint) -> Vec<uint8> {
    let hb = header.asBytes()
    var out: Vec<uint8> = Vec.withCapacity(8 + hb.len() + dataLen)
    let lenLe = (hb.len() as uint64).toLeBytes()
    out.extendFromSlice(&lenLe[..])
    out.extendFromSlice(hb)
    var i: uint = 0
    while i < dataLen {
        out.push(0)
        i += 1
    }
    out
}

@test
func rejectsMalformedHeaderSizesAndEncoding() {
    // < 8 bytes -> HeaderTooSmall
    let e1 = SafeTensors.deserialize(&[1, 2, 3]).unwrapErr()
    assertEq(e1.kind(), ErrorKind.HeaderTooSmall)

    // > MAX_HEADER_SIZE -> HeaderTooLarge
    var huge: [uint8; 16] = [0; 16]
    let tooBig = ((MAX_HEADER_SIZE as uint64) + 1).toLeBytes()
    var i: uint = 0
    while i < 8 { huge[i] = tooBig[i]; i += 1 }
    let e2 = SafeTensors.deserialize(&huge[..]).unwrapErr()
    assertEq(e2.kind(), ErrorKind.HeaderTooLarge)

    // Claims header longer than buffer -> HeaderTooSmall
    var trunc: [uint8; 12] = [0; 12]
    let claims100 = (100 as uint64).toLeBytes()
    i = 0
    while i < 8 { trunc[i] = claims100[i]; i += 1 }
    let e3 = SafeTensors.deserialize(&trunc[..]).unwrapErr()
    assertEq(e3.kind(), ErrorKind.HeaderTooSmall)

    // Invalid UTF-8 in header -> InvalidHeaderUtf8
    var badUtf8: Vec<uint8> = Vec.new()
    let len4 = (4 as uint64).toLeBytes()
    badUtf8.extendFromSlice(&len4[..])
    badUtf8.push(0xFF)
    badUtf8.push(0xFE)
    badUtf8.push(0x80)
    badUtf8.push(0x81)
    let e4 = SafeTensors.deserialize(badUtf8.asSlice()).unwrapErr()
    assertEq(e4.kind(), ErrorKind.InvalidHeaderUtf8)

    // Non-object JSON header (`[]`) -> InvalidHeaderJson
    let arrRaw = makeRaw("[]", 0)
    let e5 = SafeTensors.deserialize(arrRaw.asSlice()).unwrapErr()
    assertEq(e5.kind(), ErrorKind.InvalidHeaderJson)

    // Non-string value in `__metadata__` -> InvalidHeaderDeserialization
    let badMeta = makeRaw(r#"{"__metadata__":{"count":42}}"#, 0)
    let e6 = SafeTensors.deserialize(badMeta.asSlice()).unwrapErr()
    assertEq(e6.kind(), ErrorKind.InvalidHeaderDeserialization)
}

@test
func rejectsDuplicateKeysInvalidDtypesAndShapeOverflow() {
    // Duplicate tensor key -> DuplicateTensorName
    let dup = makeRaw(
        r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
        2,
    )
    let e1 = SafeTensors.deserialize(dup.asSlice()).unwrapErr()
    assertEq(e1.kind(), ErrorKind.DuplicateTensorName)

    // Unknown dtype -> InvalidDType
    let badDt = makeRaw(r#"{"w":{"dtype":"INT128","shape":[1],"data_offsets":[0,16]}}"#, 16)
    let e2 = SafeTensors.deserialize(badDt.asSlice()).unwrapErr()
    assertEq(e2.kind(), ErrorKind.InvalidDType)

    // Shape multiplication overflow -> ShapeOverflow
    let ovf = makeRaw(r#"{"w":{"dtype":"F32","shape":[1000000000000,1000000000000],"data_offsets":[0,4]}}"#, 4)
    let e3 = SafeTensors.deserialize(ovf.asSlice()).unwrapErr()
    assertEq(e3.kind(), ErrorKind.ShapeOverflow)

    // Non-byte-aligned sub-byte dtype -> TensorInvalidInfo
    let badF4 = makeRaw(r#"{"w":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}}"#, 2)
    let e4 = SafeTensors.deserialize(badF4.asSlice()).unwrapErr()
    assertEq(e4.kind(), ErrorKind.TensorInvalidInfo)
}

@test
func rejectsOutOfBoundsOverlapsGapsTrailingBytesAndSizeMismatch() {
    // Out-of-bounds offset -> InvalidOffset
    let oob = makeRaw(r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, 2)
    assertEq(SafeTensors.deserialize(oob.asSlice()).unwrapErr().kind(), ErrorKind.InvalidOffset)

    // Inverted offset [4, 2] -> InvalidOffset
    let inv = makeRaw(r#"{"w":{"dtype":"U8","shape":[2],"data_offsets":[4,2]}}"#, 4)
    assertEq(SafeTensors.deserialize(inv.asSlice()).unwrapErr().kind(), ErrorKind.InvalidOffset)

    // Mismatched span length vs shape -> TensorInvalidInfo
    let mismatch = makeRaw(r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, 4)
    assertEq(SafeTensors.deserialize(mismatch.asSlice()).unwrapErr().kind(), ErrorKind.TensorInvalidInfo)

    // Overlapping offsets -> OverlappingOffsets
    let overlap = makeRaw(
        r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#,
        6,
    )
    assertEq(SafeTensors.deserialize(overlap.asSlice()).unwrapErr().kind(), ErrorKind.OverlappingOffsets)

    // Gap between tensors -> IncompleteMetadata
    let gap = makeRaw(
        r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}"#,
        6,
    )
    assertEq(SafeTensors.deserialize(gap.asSlice()).unwrapErr().kind(), ErrorKind.IncompleteMetadata)

    // Unaccounted trailing bytes -> IncompleteMetadata
    let trailing = makeRaw(r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#, 4)
    assertEq(SafeTensors.deserialize(trailing.asSlice()).unwrapErr().kind(), ErrorKind.IncompleteMetadata)

    // Writer rejects duplicate names and reserved `__metadata__` tensor name.
    let t = OwnedTensor.new(DType.U8, vec[2], vec[1, 2]).unwrap()
    assertEq(
        safetensors.serialize(&[("a", &t), ("a", &t)], None).unwrapErr().kind(),
        ErrorKind.DuplicateTensorName,
    )
    assertEq(
        safetensors.serialize(&[("__metadata__", &t)], None).unwrapErr().kind(),
        ErrorKind.TensorInvalidInfo,
    )
}
