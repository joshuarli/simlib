//! Sealed tuning/qualification/holdout split validation.
//!
//! A [`crate::split::SplitCatalog`] freezes one versioned split identity with three disjoint
//! seed-pair populations: tuning, qualification and holdout. Construction
//! rejects empty roles, duplicate pairs or seed values within a role, and any
//! seed value shared between roles. The catalog is immutable and carries a
//! canonical fixed-width digest so later validation is tied to one exact
//! sealed split declaration.
//!
//! [`crate::split::SplitCatalog::validate_experiment`] requires an experiment manifest to
//! use the catalog's split identity and exactly the seed population declared
//! for the manifest's split role: extra seeds, missing seeds and seeds taken
//! from another split all fail closed. Any use of a holdout seed by a
//! non-holdout (tuning or qualification) experiment or tuning request is
//! reported as a holdout tuning violation rather than silently accepted.
//!
//! [`crate::split::SplitCatalog::authorize_tuning`] issues an immutable
//! [`crate::split::TuningAuthorization`] bound to the catalog digest. Only tuning-split seed
//! pairs can be authorized; holdout and qualification seeds are rejected.
//!
//! The model is deliberately seed-pair based: a matched pair shares one seed
//! value by design, while an independent pair declares two seed values. Seed
//! values are globally unique across a catalog, so a seed cannot appear in two
//! splits even through different pair compositions.

use std::fmt;

use crate::canonical::{JsonError, JsonWriter, fnv1a64_digest};
use crate::manifest::{
    ExperimentManifest, SeedMatching, SeedPair, SplitDeclaration, SplitRole, canonical_seed_pairs,
    token_reason, write_seed_pairs,
};

/// Role order used for canonical catalog encoding.
const ROLE_ORDER: [SplitRole; 3] = [
    SplitRole::Tuning,
    SplitRole::Qualification,
    SplitRole::Holdout,
];

/// Fail-closed split validation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitError {
    /// A split catalog field failed validation.
    InvalidField {
        /// Field name.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// A split role has no declared seed pairs.
    MissingSplitRole {
        /// Empty role.
        role: SplitRole,
    },
    /// A seed pair is invalid on its own (matched arms with unequal seeds).
    InvalidSeedPair {
        /// Offending pair.
        pair: SeedPair,
    },
    /// A seed pair was declared twice within a role.
    DuplicateSeedPair {
        /// Role repeating the pair.
        role: SplitRole,
        /// Repeated pair.
        pair: SeedPair,
    },
    /// A seed value was declared twice within a role.
    DuplicateSeedValue {
        /// Role repeating the seed.
        role: SplitRole,
        /// Repeated seed value.
        seed: u64,
    },
    /// A seed value appears in more than one split role.
    SeedInMultipleSplits {
        /// Shared seed value.
        seed: u64,
        /// First role declaring the seed.
        first: SplitRole,
        /// Second role declaring the same seed.
        second: SplitRole,
    },
    /// A manifest declares a different split identity than the catalog.
    SplitIdentityMismatch {
        /// Manifest split declaration.
        declared: SplitDeclaration,
        /// Catalog split name.
        catalog_name: String,
        /// Catalog split version.
        catalog_version: u32,
    },
    /// A non-holdout experiment or tuning request touched a holdout seed.
    HoldoutTuningViolation {
        /// Offending pair.
        pair: SeedPair,
        /// Role of the experiment or request using holdout seeds.
        requested_role: SplitRole,
    },
    /// A pair belongs to a different split role than the requested one.
    SeedOutsideDeclaredSplit {
        /// Offending pair.
        pair: SeedPair,
        /// Role the request or manifest declares.
        declared_role: SplitRole,
        /// Role that actually declares the pair or one of its seeds.
        found_role: SplitRole,
    },
    /// A pair has the declared seed values but a different matching mode.
    SeedMatchingMismatch {
        /// Pair declared by the catalog.
        declared: SeedPair,
        /// Pair supplied by the manifest or request.
        found: SeedPair,
        /// Role declaring the pair.
        role: SplitRole,
    },
    /// A pair is not declared in any split role of the catalog.
    UndeclaredSeed {
        /// Offending pair.
        pair: SeedPair,
        /// Role the request or manifest declares.
        declared_role: SplitRole,
    },
    /// A declared seed pair of the manifest's split role is absent from the
    /// manifest seed population.
    MissingSeedPair {
        /// Omitted pair.
        pair: SeedPair,
        /// Role declaring the pair.
        role: SplitRole,
    },
    /// A tuning request was empty or repeated a seed pair.
    InvalidTuningRequest {
        /// Failure reason.
        reason: &'static str,
    },
    /// A tuning authorization was issued for a different catalog digest.
    StaleAuthorization {
        /// Digest of this catalog.
        expected: String,
        /// Digest recorded on the authorization.
        found: String,
    },
    /// Canonical catalog encoding failed after validation.
    Serialization(JsonError),
}

impl fmt::Display for SplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidField { field, reason } => {
                write!(f, "invalid split field {field}: {reason}")
            }
            Self::MissingSplitRole { role } => {
                write!(f, "split role {} has no declared seed pairs", role.as_str())
            }
            Self::InvalidSeedPair { pair } => write!(
                f,
                "invalid seed pair ({}, {}, {}): matched arms require equal seeds",
                pair.control_seed,
                pair.intervention_seed,
                pair.matching.as_str()
            ),
            Self::DuplicateSeedPair { role, pair } => write!(
                f,
                "duplicate seed pair ({}, {}) in split {}",
                pair.control_seed,
                pair.intervention_seed,
                role.as_str()
            ),
            Self::DuplicateSeedValue { role, seed } => {
                write!(f, "duplicate seed value {seed} in split {}", role.as_str())
            }
            Self::SeedInMultipleSplits {
                seed,
                first,
                second,
            } => write!(
                f,
                "seed value {seed} appears in both split {} and split {}",
                first.as_str(),
                second.as_str()
            ),
            Self::SplitIdentityMismatch {
                declared,
                catalog_name,
                catalog_version,
            } => write!(
                f,
                "manifest split {}@{} does not match catalog split {catalog_name}@{catalog_version}",
                declared.name, declared.version
            ),
            Self::HoldoutTuningViolation {
                pair,
                requested_role,
            } => write!(
                f,
                "holdout seed pair ({}, {}) may not be used by split request {}",
                pair.control_seed,
                pair.intervention_seed,
                requested_role.as_str()
            ),
            Self::SeedOutsideDeclaredSplit {
                pair,
                declared_role,
                found_role,
            } => write!(
                f,
                "seed pair ({}, {}) belongs to split {} but was used for split {}",
                pair.control_seed,
                pair.intervention_seed,
                found_role.as_str(),
                declared_role.as_str()
            ),
            Self::SeedMatchingMismatch {
                declared,
                found,
                role,
            } => write!(
                f,
                "seed pair matching mode {} does not match declared {} for split {}",
                found.matching.as_str(),
                declared.matching.as_str(),
                role.as_str()
            ),
            Self::UndeclaredSeed {
                pair,
                declared_role,
            } => write!(
                f,
                "seed pair ({}, {}) is not declared in any split (requested {})",
                pair.control_seed,
                pair.intervention_seed,
                declared_role.as_str()
            ),
            Self::MissingSeedPair { pair, role } => write!(
                f,
                "manifest is missing declared seed pair ({}, {}) of split {}",
                pair.control_seed,
                pair.intervention_seed,
                role.as_str()
            ),
            Self::InvalidTuningRequest { reason } => {
                write!(f, "invalid tuning request: {reason}")
            }
            Self::StaleAuthorization { expected, found } => write!(
                f,
                "tuning authorization digest {found} does not match catalog {expected}"
            ),
            Self::Serialization(error) => write!(f, "split catalog encoding failed: {error}"),
        }
    }
}

impl std::error::Error for SplitError {}

fn role_slice(catalog: &SplitCatalog, role: SplitRole) -> &[SeedPair] {
    match role {
        SplitRole::Tuning => &catalog.tuning,
        SplitRole::Qualification => &catalog.qualification,
        SplitRole::Holdout => &catalog.holdout,
    }
}

fn role_contains_seed(pairs: &[SeedPair], seed: u64) -> bool {
    pairs
        .iter()
        .any(|pair| pair.control_seed == seed || pair.intervention_seed == seed)
}

fn validate_role_pairs(role: SplitRole, pairs: &[SeedPair]) -> Result<Vec<u64>, SplitError> {
    if pairs.is_empty() {
        return Err(SplitError::MissingSplitRole { role });
    }
    let mut seen_pairs: Vec<(u64, u64)> = Vec::with_capacity(pairs.len());
    let mut seeds: Vec<u64> = Vec::with_capacity(pairs.len() * 2);
    for &pair in pairs {
        if pair.matching == SeedMatching::MatchedExogenous
            && pair.control_seed != pair.intervention_seed
        {
            return Err(SplitError::InvalidSeedPair { pair });
        }
        let key = (pair.control_seed, pair.intervention_seed);
        if seen_pairs.contains(&key) {
            return Err(SplitError::DuplicateSeedPair { role, pair });
        }
        seen_pairs.push(key);
        let pair_seeds: &[u64] = if pair.control_seed == pair.intervention_seed {
            &[pair.control_seed]
        } else {
            &[pair.control_seed, pair.intervention_seed]
        };
        for &seed in pair_seeds {
            if seeds.contains(&seed) {
                return Err(SplitError::DuplicateSeedValue { role, seed });
            }
            seeds.push(seed);
        }
    }
    Ok(seeds)
}

/// Immutable, sealed split catalog with one versioned identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitCatalog {
    name: String,
    version: u32,
    tuning: Vec<SeedPair>,
    qualification: Vec<SeedPair>,
    holdout: Vec<SeedPair>,
    digest: String,
}

impl SplitCatalog {
    /// Validates and seals a split catalog.
    ///
    /// All three roles must declare at least one seed pair. Seed pairs are
    /// stored canonically ordered; declaration order does not affect the
    /// digest.
    ///
    /// # Errors
    ///
    /// Returns [`SplitError`] when the name or version is invalid, a role is
    /// empty, a pair is malformed or duplicated, a seed value repeats within a
    /// role, or a seed value is shared between roles.
    pub fn new(
        name: &str,
        version: u32,
        tuning: Vec<SeedPair>,
        qualification: Vec<SeedPair>,
        holdout: Vec<SeedPair>,
    ) -> Result<Self, SplitError> {
        token_reason(name).map_err(|reason| SplitError::InvalidField {
            field: "split.name",
            reason,
        })?;
        if version == 0 {
            return Err(SplitError::InvalidField {
                field: "split.version",
                reason: "must be at least one",
            });
        }
        let tuning_seeds = validate_role_pairs(SplitRole::Tuning, &tuning)?;
        let qualification_seeds = validate_role_pairs(SplitRole::Qualification, &qualification)?;
        let holdout_seeds = validate_role_pairs(SplitRole::Holdout, &holdout)?;
        let role_seeds: [(SplitRole, &[u64]); 3] = [
            (SplitRole::Tuning, &tuning_seeds),
            (SplitRole::Qualification, &qualification_seeds),
            (SplitRole::Holdout, &holdout_seeds),
        ];
        for (index, &(first_role, first_seeds)) in role_seeds.iter().enumerate() {
            for &(second_role, second_seeds) in &role_seeds[index + 1..] {
                for &seed in first_seeds {
                    if second_seeds.contains(&seed) {
                        return Err(SplitError::SeedInMultipleSplits {
                            seed,
                            first: first_role,
                            second: second_role,
                        });
                    }
                }
            }
        }
        let catalog = Self {
            name: name.to_owned(),
            version,
            tuning: canonical_seed_pairs(&tuning),
            qualification: canonical_seed_pairs(&qualification),
            holdout: canonical_seed_pairs(&holdout),
            digest: String::new(),
        };
        let json = encode_catalog(&catalog).map_err(SplitError::Serialization)?;
        let digest = fnv1a64_digest(json.as_bytes());
        Ok(Self { digest, ..catalog })
    }

    /// Returns the split name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the split version.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Returns the canonical digest (`fnv1a64:<16 hex>`) of the sealed
    /// catalog.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Builds the [`SplitDeclaration`] for `role` under this catalog.
    #[must_use]
    pub fn declaration(&self, role: SplitRole) -> SplitDeclaration {
        SplitDeclaration {
            name: self.name.clone(),
            version: self.version,
            role,
        }
    }

    /// Returns the canonically ordered seed pairs declared for `role`.
    #[must_use]
    pub fn pairs_for(&self, role: SplitRole) -> &[SeedPair] {
        role_slice(self, role)
    }

    fn find_pair_role(&self, pair: SeedPair) -> Option<SplitRole> {
        ROLE_ORDER
            .into_iter()
            .find(|&role| role_slice(self, role).contains(&pair))
    }

    fn find_declared_matching(&self, role: SplitRole, pair: SeedPair) -> Option<SeedPair> {
        role_slice(self, role).iter().copied().find(|candidate| {
            candidate.control_seed == pair.control_seed
                && candidate.intervention_seed == pair.intervention_seed
        })
    }

    fn find_seed_roles(&self, pair: SeedPair) -> Vec<SplitRole> {
        let mut roles = Vec::new();
        for role in ROLE_ORDER {
            if role_contains_seed(role_slice(self, role), pair.control_seed)
                || role_contains_seed(role_slice(self, role), pair.intervention_seed)
                || role_slice(self, role).contains(&pair)
            {
                roles.push(role);
            }
        }
        roles
    }

    fn classify_foreign_pair(&self, pair: SeedPair, requested_role: SplitRole) -> SplitError {
        if let Some(declared) = self.find_declared_matching(requested_role, pair) {
            return SplitError::SeedMatchingMismatch {
                declared,
                found: pair,
                role: requested_role,
            };
        }
        if let Some(role) = self.find_pair_role(pair) {
            if role != requested_role {
                if role == SplitRole::Holdout && requested_role != SplitRole::Holdout {
                    return SplitError::HoldoutTuningViolation {
                        pair,
                        requested_role,
                    };
                }
                return SplitError::SeedOutsideDeclaredSplit {
                    pair,
                    declared_role: requested_role,
                    found_role: role,
                };
            }
            return SplitError::SeedOutsideDeclaredSplit {
                pair,
                declared_role: requested_role,
                found_role: role,
            };
        }
        if let Some(declared) = ROLE_ORDER
            .into_iter()
            .find_map(|role| self.find_declared_matching(role, pair))
        {
            return SplitError::SeedMatchingMismatch {
                declared,
                found: pair,
                role: requested_role,
            };
        }
        let seed_roles = self.find_seed_roles(pair);
        if seed_roles
            .iter()
            .any(|&role| role == SplitRole::Holdout && requested_role != SplitRole::Holdout)
        {
            return SplitError::HoldoutTuningViolation {
                pair,
                requested_role,
            };
        }
        if let Some(&role) = seed_roles.iter().find(|&&role| role != requested_role) {
            return SplitError::SeedOutsideDeclaredSplit {
                pair,
                declared_role: requested_role,
                found_role: role,
            };
        }
        SplitError::UndeclaredSeed {
            pair,
            declared_role: requested_role,
        }
    }

    /// Validates that `manifest` uses this catalog's split identity and
    /// exactly the seed population of its declared split role.
    ///
    /// Missing declared pairs, foreign seeds, matching-mode mismatches and any
    /// holdout seed used outside the holdout split fail closed.
    ///
    /// # Errors
    ///
    /// Returns the first [`SplitError`] found.
    pub fn validate_experiment(&self, manifest: &ExperimentManifest) -> Result<(), SplitError> {
        let split = manifest.split();
        if split.name != self.name || split.version != self.version {
            return Err(SplitError::SplitIdentityMismatch {
                declared: split.clone(),
                catalog_name: self.name.clone(),
                catalog_version: self.version,
            });
        }
        let requested_role = split.role;
        let declared_pairs = self.pairs_for(requested_role);
        for &pair in manifest.seed_population() {
            if declared_pairs.contains(&pair) {
                continue;
            }
            return Err(self.classify_foreign_pair(pair, requested_role));
        }
        for &declared in declared_pairs {
            if !manifest.seed_population().contains(&declared) {
                return Err(SplitError::MissingSeedPair {
                    pair: declared,
                    role: requested_role,
                });
            }
        }
        Ok(())
    }

    /// Validates a tuning seed request against the sealed split.
    ///
    /// Only declared tuning pairs are accepted. Qualification seeds, holdout
    /// seeds (reported as [`SplitError::HoldoutTuningViolation`]) and
    /// undeclared seeds fail closed. The request must be nonempty and free of
    /// duplicates.
    ///
    /// # Errors
    ///
    /// Returns the first [`SplitError`] found.
    pub fn validate_tuning(&self, pairs: &[SeedPair]) -> Result<(), SplitError> {
        if pairs.is_empty() {
            return Err(SplitError::InvalidTuningRequest {
                reason: "request must contain at least one seed pair",
            });
        }
        let mut seen: Vec<(u64, u64)> = Vec::with_capacity(pairs.len());
        for &pair in pairs {
            if pair.matching == SeedMatching::MatchedExogenous
                && pair.control_seed != pair.intervention_seed
            {
                return Err(SplitError::InvalidSeedPair { pair });
            }
            let key = (pair.control_seed, pair.intervention_seed);
            if seen.contains(&key) {
                return Err(SplitError::InvalidTuningRequest {
                    reason: "request contains a duplicate seed pair",
                });
            }
            seen.push(key);
            if self.pairs_for(SplitRole::Tuning).contains(&pair) {
                continue;
            }
            return Err(self.classify_foreign_pair(pair, SplitRole::Tuning));
        }
        Ok(())
    }

    /// Issues an immutable tuning authorization for `pairs` if they are all
    /// declared tuning pairs of this sealed catalog.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SplitCatalog::validate_tuning`].
    pub fn authorize_tuning(&self, pairs: &[SeedPair]) -> Result<TuningAuthorization, SplitError> {
        self.validate_tuning(pairs)?;
        Ok(TuningAuthorization {
            catalog_digest: self.digest.clone(),
            pairs: canonical_seed_pairs(pairs),
            tuning_only: true,
        })
    }

    /// Verifies that a tuning authorization was issued for this catalog and
    /// still names only declared tuning pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SplitError::StaleAuthorization`] when the catalog digest
    /// differs, or a tuning validation error when the authorization names
    /// invalid pairs.
    pub fn verify_authorization(
        &self,
        authorization: &TuningAuthorization,
    ) -> Result<(), SplitError> {
        if authorization.catalog_digest != self.digest {
            return Err(SplitError::StaleAuthorization {
                expected: self.digest.clone(),
                found: authorization.catalog_digest.clone(),
            });
        }
        if !authorization.tuning_only {
            return Err(SplitError::InvalidTuningRequest {
                reason: "authorization is not tuning-only",
            });
        }
        self.validate_tuning(&authorization.pairs)
    }
}

/// Immutable proof that a tuning request was checked against one sealed
/// catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuningAuthorization {
    catalog_digest: String,
    pairs: Vec<SeedPair>,
    tuning_only: bool,
}

impl TuningAuthorization {
    /// Returns the digest of the catalog that issued this authorization.
    #[must_use]
    pub fn catalog_digest(&self) -> &str {
        &self.catalog_digest
    }

    /// Returns the canonically ordered authorized tuning pairs.
    #[must_use]
    pub fn pairs(&self) -> &[SeedPair] {
        &self.pairs
    }

    /// Returns whether the authorization is restricted to the tuning split.
    /// Always `true` for authorizations issued by a [`SplitCatalog`].
    #[must_use]
    pub fn is_tuning_only(&self) -> bool {
        self.tuning_only
    }
}

fn encode_catalog(catalog: &SplitCatalog) -> Result<String, JsonError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string("simlib.experiment.split_catalog")?;
    writer.key("version")?;
    writer.string("1")?;
    writer.key("name")?;
    writer.string(&catalog.name)?;
    writer.key("split_version")?;
    writer.u64(u64::from(catalog.version))?;
    writer.key("splits")?;
    writer.begin_array()?;
    for role in ROLE_ORDER {
        writer.begin_object()?;
        writer.key("role")?;
        writer.string(role.as_str())?;
        writer.key("seed_population")?;
        write_seed_pairs(&mut writer, &canonical_seed_pairs(catalog.pairs_for(role)))?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.end_object()?;
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_seed_contains_checks_both_arms() {
        let pair = SeedPair::independent(3, 4);
        assert!(role_contains_seed(&[pair], 3));
        assert!(role_contains_seed(&[pair], 4));
        assert!(!role_contains_seed(&[pair], 5));
    }
}
