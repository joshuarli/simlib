//! Consumer-owned identity strings recorded in replay envelopes.
//!
//! Identities cover engine, ruleset, payload schema and fidelity profile. They
//! are validated printable ASCII identifiers so that the envelope encoding is
//! canonical, and they are compared field by field so a wrong profile, schema
//! or ruleset is rejected with an explicit mismatch.

use core::fmt;
use core::str::FromStr;

/// Maximum encoded length of one identity string in bytes.
pub const MAX_IDENTITY_LEN: usize = 128;

/// Reasons an identity string is not a valid canonical identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdentityError {
    /// The identifier was empty.
    Empty,
    /// The identifier exceeded [`MAX_IDENTITY_LEN`].
    TooLong {
        /// Length of the rejected identifier in bytes.
        len: usize,
        /// Maximum allowed length in bytes.
        max: usize,
    },
    /// The identifier contains a character outside printable ASCII (`!`..=`~`).
    InvalidCharacter(char),
    /// The encoded identifier bytes were not valid UTF-8.
    InvalidUtf8,
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("identity is empty"),
            Self::TooLong { len, max } => {
                write!(f, "identity is {len} bytes, maximum is {max}")
            }
            Self::InvalidCharacter(found) => {
                write!(
                    f,
                    "identity contains non-printable-ASCII character {found:?}"
                )
            }
            Self::InvalidUtf8 => f.write_str("identity bytes are not valid UTF-8"),
        }
    }
}

impl std::error::Error for IdentityError {}

/// A validated engine, ruleset, schema or profile identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Identity(String);

impl Identity {
    /// Validates `value` as a non-empty printable-ASCII identifier of at most
    /// [`MAX_IDENTITY_LEN`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] when the value is empty, too long or contains
    /// a non-printable-ASCII character.
    pub fn new(value: &str) -> Result<Self, IdentityError> {
        if value.is_empty() {
            return Err(IdentityError::Empty);
        }
        if value.len() > MAX_IDENTITY_LEN {
            return Err(IdentityError::TooLong {
                len: value.len(),
                max: MAX_IDENTITY_LEN,
            });
        }
        if let Some(found) = value.chars().find(|ch| !ch.is_ascii_graphic()) {
            return Err(IdentityError::InvalidCharacter(found));
        }
        Ok(Self(value.to_owned()))
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, IdentityError> {
        let text = core::str::from_utf8(bytes).map_err(|_| IdentityError::InvalidUtf8)?;
        Self::new(text)
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Identity {
    type Err = IdentityError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

/// Which identity field was involved in a mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdentityField {
    /// Engine identity.
    Engine,
    /// Ruleset identity.
    Ruleset,
    /// Consumer payload schema identity.
    Schema,
    /// Fidelity profile identity.
    Profile,
}

impl IdentityField {
    /// Stable lowercase identifier used in diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::Ruleset => "ruleset",
            Self::Schema => "schema",
            Self::Profile => "profile",
        }
    }
}

impl fmt::Display for IdentityField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A valid artifact carries a different identity than the consumer expects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityMismatch {
    /// The identity field that differed.
    pub field: IdentityField,
    /// Identity expected by the consumer.
    pub expected: Identity,
    /// Identity recorded in the artifact.
    pub actual: Identity,
}

impl fmt::Display for IdentityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} identity mismatch: expected `{}`, artifact has `{}`",
            self.field, self.expected, self.actual
        )
    }
}

impl std::error::Error for IdentityMismatch {}

/// The four identities recorded in every replay artifact.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArtifactIdentity {
    /// Engine that produced the checkpoint.
    pub engine: Identity,
    /// Ruleset that produced the checkpoint.
    pub ruleset: Identity,
    /// Schema of the opaque consumer payload.
    pub schema: Identity,
    /// Fidelity profile that produced the checkpoint.
    pub profile: Identity,
}

impl ArtifactIdentity {
    /// Constructs an identity tuple from already validated identifiers.
    #[must_use]
    pub fn new(engine: Identity, ruleset: Identity, schema: Identity, profile: Identity) -> Self {
        Self {
            engine,
            ruleset,
            schema,
            profile,
        }
    }

    /// Checks `self` as the expected identity against an artifact's identity.
    ///
    /// # Errors
    ///
    /// Returns the first mismatch in engine, ruleset, schema, profile order.
    pub fn check(&self, actual: &Self) -> Result<(), IdentityMismatch> {
        if self.engine != actual.engine {
            return Err(IdentityMismatch {
                field: IdentityField::Engine,
                expected: self.engine.clone(),
                actual: actual.engine.clone(),
            });
        }
        if self.ruleset != actual.ruleset {
            return Err(IdentityMismatch {
                field: IdentityField::Ruleset,
                expected: self.ruleset.clone(),
                actual: actual.ruleset.clone(),
            });
        }
        if self.schema != actual.schema {
            return Err(IdentityMismatch {
                field: IdentityField::Schema,
                expected: self.schema.clone(),
                actual: actual.schema.clone(),
            });
        }
        if self.profile != actual.profile {
            return Err(IdentityMismatch {
                field: IdentityField::Profile,
                expected: self.profile.clone(),
                actual: actual.profile.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn first_mismatch(
        &self,
        actual: &Self,
    ) -> Option<(IdentityField, Identity, Identity)> {
        match self.check(actual) {
            Ok(()) => None,
            Err(mismatch) => Some((mismatch.field, mismatch.expected, mismatch.actual)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_validation_rejects_invalid_forms() {
        assert_eq!(Identity::new(""), Err(IdentityError::Empty));
        assert_eq!(
            Identity::new("bad name"),
            Err(IdentityError::InvalidCharacter(' '))
        );
        assert_eq!(
            Identity::new("bad\nname"),
            Err(IdentityError::InvalidCharacter('\n'))
        );
        let too_long = "a".repeat(MAX_IDENTITY_LEN + 1);
        assert_eq!(
            Identity::new(&too_long),
            Err(IdentityError::TooLong {
                len: MAX_IDENTITY_LEN + 1,
                max: MAX_IDENTITY_LEN,
            })
        );
        assert!(Identity::new("engine@v1.2.3").is_ok());
    }

    #[test]
    fn identity_mismatch_reports_field_and_values() {
        let expected = ArtifactIdentity::new(
            Identity::new("engine").unwrap(),
            Identity::new("rules-a").unwrap(),
            Identity::new("schema-1").unwrap(),
            Identity::new("profile-dev").unwrap(),
        );
        let actual = ArtifactIdentity::new(
            Identity::new("engine").unwrap(),
            Identity::new("rules-a").unwrap(),
            Identity::new("schema-1").unwrap(),
            Identity::new("profile-prod").unwrap(),
        );
        let mismatch = expected.check(&actual).unwrap_err();
        assert_eq!(mismatch.field, IdentityField::Profile);
        assert_eq!(mismatch.expected.as_str(), "profile-dev");
        assert_eq!(mismatch.actual.as_str(), "profile-prod");
    }
}
