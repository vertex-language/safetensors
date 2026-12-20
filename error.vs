/// Error types for `safetensors`.
package safetensors

import { Error as CoreError } from "error"
import { Debug, Display, Formatter, Error as FmtError } from "fmt"
import "io"
import { Result as StdResult } from "result"

/// Category of a `safetensors` error.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ErrorKind {
    HeaderTooSmall
    HeaderTooLarge
    InvalidHeaderUtf8
    InvalidHeaderJson
    InvalidHeaderDeserialization
    InvalidDType
    InvalidOffset
    ShapeOverflow
    TensorInvalidInfo
    IncompleteMetadata
    OverlappingOffsets
    TensorNotFound
    DuplicateTensorName
    InvalidIndex
    UnsafeShardPath
    Io
}

/// Error returned by `safetensors` parsing, validation, and I/O operations.
public struct Error {
    kind: ErrorKind
    message: string
    ioError: Option<io.Error>
}

implement Error {
    internal func new(kind: ErrorKind, message: string) -> Error {
        Error { kind, message, ioError: None }
    }

    internal func fromIo(err: io.Error) -> Error {
        let msg = format("{err}")
        Error { kind: ErrorKind.Io, message: msg, ioError: Some(err) }
    }

    /// Returns the structured `ErrorKind`.
    public func kind(&self) -> ErrorKind { self.kind }

    /// Returns a human-readable error message.
    public func message(&self) -> &string { self.message.asStr() }
}

implement From<io.Error> for Error {
    func from(err: io.Error) -> Error { Error.fromIo(err) }
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) raises FmtError {
        f.writeStr(self.message.asStr())?
    }
}

implement Debug for Error {
    func fmt(&self, f: &mut Formatter) raises FmtError {
        write(f, "safetensors.Error {{ kind: {:?}, message: {:?} }}", self.kind, self.message.asStr())?
    }
}

implement CoreError for Error {
    func source(&self) -> Option<&dyn CoreError> {
        match &self.ioError {
            Some(e) => Some(e as &dyn CoreError)
            None => None
        }
    }
}

/// Convenience result alias for `safetensors`.
public type Result<T> = StdResult<T, Error>
