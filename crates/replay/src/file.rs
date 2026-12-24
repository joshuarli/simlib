//! Host file persistence for replay artifacts.
//!
//! Writing uses a temporary file in the target's own directory followed by an
//! atomic rename, so a failed or interrupted write leaves any previous
//! artifact intact. Reading decodes through [`Envelope::decode`], which
//! verifies the authenticated digest before returning the artifact.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::envelope::{Envelope, EnvelopeError};

/// Reasons a replay artifact file operation failed.
#[derive(Debug)]
pub enum FileError {
    /// The stored bytes were not a valid envelope or failed digest
    /// verification.
    Envelope(EnvelopeError),
    /// A host filesystem operation failed.
    Io {
        /// Path involved in the operation.
        path: PathBuf,
        /// Human-readable operation label.
        action: &'static str,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// The target path has no file name in a directory and cannot be replaced
    /// atomically.
    InvalidTarget(PathBuf),
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Envelope(error) => write!(f, "artifact verification failed: {error}"),
            Self::Io {
                path,
                action,
                source,
            } => write!(f, "{action} at {}: {source}", path.display()),
            Self::InvalidTarget(path) => {
                write!(f, "invalid artifact target path: {}", path.display())
            }
        }
    }
}

impl std::error::Error for FileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Envelope(error) => Some(error),
            Self::Io { source, .. } => Some(source),
            Self::InvalidTarget(_) => None,
        }
    }
}

fn temp_path_for(path: &Path) -> Result<PathBuf, FileError> {
    let name = path
        .file_name()
        .ok_or_else(|| FileError::InvalidTarget(path.to_path_buf()))?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut temp_name = OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(".{}.tmp", std::process::id()));
    Ok(parent.join(temp_name))
}

/// Atomically replaces `path` with `bytes` using a temporary file in the same
/// directory and a rename.
///
/// # Errors
///
/// Returns [`FileError`] when the temporary file cannot be created, written,
/// synced or renamed. On any failure the previous target file is untouched and
/// the temporary file is removed.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), FileError> {
    write_atomic_with(path, |file| file.write_all(bytes))
}

/// Atomically replaces `path` with bytes produced by `write`.
///
/// `write` receives the temporary file opened in the target directory. If it
/// fails, returns an error or any later sync/rename step fails, the previous
/// target file remains intact and the temporary file is removed. This hook
/// exists for host tools and tests that need to model an interrupted write.
///
/// # Errors
///
/// Returns [`FileError`] when the write hook fails or the temporary file cannot
/// be created, synced or renamed.
pub fn write_atomic_with<F>(path: &Path, write: F) -> Result<(), FileError>
where
    F: FnOnce(&mut fs::File) -> std::io::Result<()>,
{
    let temp = temp_path_for(path)?;
    let mut file = match OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&temp)
    {
        Ok(file) => file,
        Err(source) => {
            return Err(FileError::Io {
                path: temp,
                action: "create temporary artifact",
                source,
            });
        }
    };
    if let Err(source) = write(&mut file) {
        drop(file);
        let _ = fs::remove_file(&temp);
        return Err(FileError::Io {
            path: temp,
            action: "write temporary artifact",
            source,
        });
    }
    if let Err(source) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(&temp);
        return Err(FileError::Io {
            path: temp,
            action: "sync temporary artifact",
            source,
        });
    }
    drop(file);
    if let Err(source) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(FileError::Io {
            path: temp,
            action: "replace artifact",
            source,
        });
    }
    Ok(())
}

/// Encodes `envelope` and atomically replaces `path` with it.
///
/// # Errors
///
/// Returns [`FileError`] when encoding or atomic replacement fails.
pub fn write_artifact_atomic(path: &Path, envelope: &Envelope) -> Result<(), FileError> {
    write_atomic(path, &envelope.encode())
}

/// Reads and verifies a replay artifact from `path`.
///
/// The file bytes are decoded through [`Envelope::decode`]; truncation,
/// corruption, malformed sizes, unsupported versions and digest mismatches are
/// rejected before the payload is returned.
///
/// # Errors
///
/// Returns [`FileError::Io`] when reading fails and [`FileError::Envelope`]
/// when the bytes are not a valid verified envelope.
pub fn read_artifact(path: &Path) -> Result<Envelope, FileError> {
    let bytes = fs::read(path).map_err(|source| FileError::Io {
        path: path.to_path_buf(),
        action: "read artifact",
        source,
    })?;
    Envelope::decode(&bytes).map_err(FileError::Envelope)
}
