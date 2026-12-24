//! Sealed split catalog validation tests.

mod common;

use common::{base_spec, fixture_manifest};
use sim_experiment::manifest::{
    ExperimentManifest, SeedMatching, SeedPair, SplitDeclaration, SplitRole,
};
use sim_experiment::split::{SplitCatalog, SplitError};

fn catalog() -> SplitCatalog {
    SplitCatalog::new(
        "fixture-split",
        1,
        vec![SeedPair::matched(1), SeedPair::matched(2)],
        vec![SeedPair::matched(3), SeedPair::matched(10)],
        vec![SeedPair::matched(4), SeedPair::matched(11)],
    )
    .expect("fixture catalog")
}

fn manifest_with(
    name: &str,
    version: u32,
    role: SplitRole,
    seeds: Vec<SeedPair>,
) -> ExperimentManifest {
    let mut spec = base_spec(role, seeds);
    spec.split = SplitDeclaration {
        name: String::from(name),
        version,
        role,
    };
    ExperimentManifest::validate(spec).expect("fixture manifest")
}

#[test]
fn catalog_validates_roles_and_seals_digest() {
    let catalog = catalog();
    assert_eq!(catalog.name(), "fixture-split");
    assert_eq!(catalog.version(), 1);
    assert!(catalog.digest().starts_with("fnv1a64:"));
    assert_eq!(catalog.digest().len(), "fnv1a64:".len() + 16);
    assert_eq!(
        catalog.pairs_for(SplitRole::Tuning),
        &[SeedPair::matched(1), SeedPair::matched(2)]
    );
    assert_eq!(
        catalog.pairs_for(SplitRole::Qualification),
        &[SeedPair::matched(3), SeedPair::matched(10)]
    );
    assert_eq!(
        catalog.pairs_for(SplitRole::Holdout),
        &[SeedPair::matched(4), SeedPair::matched(11)]
    );
    assert_eq!(
        catalog.declaration(SplitRole::Holdout),
        SplitDeclaration {
            name: String::from("fixture-split"),
            version: 1,
            role: SplitRole::Holdout,
        }
    );

    // Declaration order inside a role does not change the sealed digest.
    let reordered = SplitCatalog::new(
        "fixture-split",
        1,
        vec![SeedPair::matched(2), SeedPair::matched(1)],
        vec![SeedPair::matched(10), SeedPair::matched(3)],
        vec![SeedPair::matched(11), SeedPair::matched(4)],
    )
    .unwrap();
    assert_eq!(catalog.digest(), reordered.digest());
    assert_eq!(
        reordered.pairs_for(SplitRole::Tuning),
        catalog.pairs_for(SplitRole::Tuning)
    );

    // Different split content changes the sealed digest.
    let mut other_holdout = catalog.pairs_for(SplitRole::Holdout).to_vec();
    other_holdout.push(SeedPair::matched(12));
    let extended = SplitCatalog::new(
        "fixture-split",
        1,
        catalog.pairs_for(SplitRole::Tuning).to_vec(),
        catalog.pairs_for(SplitRole::Qualification).to_vec(),
        other_holdout,
    )
    .unwrap();
    assert_ne!(catalog.digest(), extended.digest());
}

#[test]
fn catalog_construction_rejects_unsafe_splits() {
    let tuning = vec![SeedPair::matched(1)];
    let qualification = vec![SeedPair::matched(2)];
    let holdout = vec![SeedPair::matched(3)];

    assert_eq!(
        SplitCatalog::new("s", 1, Vec::new(), qualification.clone(), holdout.clone()).unwrap_err(),
        SplitError::MissingSplitRole {
            role: SplitRole::Tuning
        }
    );
    assert_eq!(
        SplitCatalog::new("s", 1, tuning.clone(), Vec::new(), holdout.clone()).unwrap_err(),
        SplitError::MissingSplitRole {
            role: SplitRole::Qualification
        }
    );
    assert_eq!(
        SplitCatalog::new("s", 1, tuning.clone(), qualification.clone(), Vec::new()).unwrap_err(),
        SplitError::MissingSplitRole {
            role: SplitRole::Holdout
        }
    );

    assert_eq!(
        SplitCatalog::new(
            "s",
            1,
            vec![SeedPair::matched(1), SeedPair::matched(1)],
            qualification.clone(),
            holdout.clone(),
        )
        .unwrap_err(),
        SplitError::DuplicateSeedPair {
            role: SplitRole::Tuning,
            pair: SeedPair::matched(1),
        }
    );

    assert_eq!(
        SplitCatalog::new(
            "s",
            1,
            vec![SeedPair::matched(1), SeedPair::independent(1, 9)],
            qualification.clone(),
            holdout.clone(),
        )
        .unwrap_err(),
        SplitError::DuplicateSeedValue {
            role: SplitRole::Tuning,
            seed: 1,
        }
    );

    assert_eq!(
        SplitCatalog::new(
            "s",
            1,
            tuning.clone(),
            vec![SeedPair::matched(1)],
            holdout.clone(),
        )
        .unwrap_err(),
        SplitError::SeedInMultipleSplits {
            seed: 1,
            first: SplitRole::Tuning,
            second: SplitRole::Qualification,
        }
    );

    assert_eq!(
        SplitCatalog::new(
            "s",
            1,
            vec![SeedPair::independent(7, 8)],
            vec![SeedPair::matched(8)],
            holdout.clone(),
        )
        .unwrap_err(),
        SplitError::SeedInMultipleSplits {
            seed: 8,
            first: SplitRole::Tuning,
            second: SplitRole::Qualification,
        }
    );

    let mismatched = SeedPair {
        control_seed: 1,
        intervention_seed: 2,
        matching: SeedMatching::MatchedExogenous,
    };
    assert_eq!(
        SplitCatalog::new(
            "s",
            1,
            vec![mismatched],
            qualification.clone(),
            holdout.clone()
        )
        .unwrap_err(),
        SplitError::InvalidSeedPair { pair: mismatched }
    );

    assert_eq!(
        SplitCatalog::new(
            "bad name",
            1,
            tuning.clone(),
            qualification.clone(),
            holdout.clone()
        )
        .unwrap_err(),
        SplitError::InvalidField {
            field: "split.name",
            reason: "must not contain whitespace or control characters",
        }
    );
    assert_eq!(
        SplitCatalog::new("", 1, tuning, qualification, holdout).unwrap_err(),
        SplitError::InvalidField {
            field: "split.name",
            reason: "must not be empty",
        }
    );
    assert_eq!(
        SplitCatalog::new(
            "s",
            0,
            vec![SeedPair::matched(1)],
            vec![SeedPair::matched(2)],
            vec![SeedPair::matched(3)],
        )
        .unwrap_err(),
        SplitError::InvalidField {
            field: "split.version",
            reason: "must be at least one",
        }
    );
}

#[test]
fn validate_experiment_accepts_exact_role_population() {
    let catalog = catalog();
    let tuning = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![SeedPair::matched(2), SeedPair::matched(1)],
    );
    assert_eq!(catalog.validate_experiment(&tuning), Ok(()));
    let qualification = manifest_with(
        "fixture-split",
        1,
        SplitRole::Qualification,
        catalog.pairs_for(SplitRole::Qualification).to_vec(),
    );
    assert_eq!(catalog.validate_experiment(&qualification), Ok(()));
    let holdout = manifest_with(
        "fixture-split",
        1,
        SplitRole::Holdout,
        catalog.pairs_for(SplitRole::Holdout).to_vec(),
    );
    assert_eq!(catalog.validate_experiment(&holdout), Ok(()));
}

#[test]
fn validate_experiment_rejects_missing_extra_and_foreign_seeds() {
    let catalog = catalog();

    let missing = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![SeedPair::matched(1)],
    );
    assert_eq!(
        catalog.validate_experiment(&missing).unwrap_err(),
        SplitError::MissingSeedPair {
            pair: SeedPair::matched(2),
            role: SplitRole::Tuning,
        }
    );

    let undeclared = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(99),
        ],
    );
    assert_eq!(
        catalog.validate_experiment(&undeclared).unwrap_err(),
        SplitError::UndeclaredSeed {
            pair: SeedPair::matched(99),
            declared_role: SplitRole::Tuning,
        }
    );

    // Qualification seed used in a tuning experiment.
    let qualification_seed_in_tuning = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(3),
        ],
    );
    assert_eq!(
        catalog
            .validate_experiment(&qualification_seed_in_tuning)
            .unwrap_err(),
        SplitError::SeedOutsideDeclaredSplit {
            pair: SeedPair::matched(3),
            declared_role: SplitRole::Tuning,
            found_role: SplitRole::Qualification,
        }
    );

    // Holdout seed used outside the holdout split is a tuning violation.
    let holdout_in_tuning = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(4),
        ],
    );
    assert_eq!(
        catalog.validate_experiment(&holdout_in_tuning).unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::matched(4),
            requested_role: SplitRole::Tuning,
        }
    );

    let holdout_in_qualification = manifest_with(
        "fixture-split",
        1,
        SplitRole::Qualification,
        vec![
            SeedPair::matched(3),
            SeedPair::matched(10),
            SeedPair::matched(11),
        ],
    );
    assert_eq!(
        catalog
            .validate_experiment(&holdout_in_qualification)
            .unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::matched(11),
            requested_role: SplitRole::Qualification,
        }
    );

    // A holdout seed reused inside a different pair composition is still
    // rejected as a holdout violation.
    let holdout_seed_reused = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::independent(4, 77),
        ],
    );
    assert_eq!(
        catalog
            .validate_experiment(&holdout_seed_reused)
            .unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::independent(4, 77),
            requested_role: SplitRole::Tuning,
        }
    );

    // Matching-mode mismatch with declared pair values.
    let matching_mismatch = manifest_with(
        "fixture-split",
        1,
        SplitRole::Tuning,
        vec![SeedPair::independent(1, 1), SeedPair::matched(2)],
    );
    assert_eq!(
        catalog.validate_experiment(&matching_mismatch).unwrap_err(),
        SplitError::SeedMatchingMismatch {
            declared: SeedPair::matched(1),
            found: SeedPair::independent(1, 1),
            role: SplitRole::Tuning,
        }
    );

    // Split identity mismatch is rejected before looking at seeds.
    let wrong_name = manifest_with(
        "other-split",
        1,
        SplitRole::Tuning,
        vec![SeedPair::matched(1)],
    );
    assert_eq!(
        catalog.validate_experiment(&wrong_name).unwrap_err(),
        SplitError::SplitIdentityMismatch {
            declared: SplitDeclaration {
                name: String::from("other-split"),
                version: 1,
                role: SplitRole::Tuning,
            },
            catalog_name: String::from("fixture-split"),
            catalog_version: 1,
        }
    );

    let wrong_version = manifest_with(
        "fixture-split",
        2,
        SplitRole::Tuning,
        catalog.pairs_for(SplitRole::Tuning).to_vec(),
    );
    assert_eq!(
        catalog.validate_experiment(&wrong_version).unwrap_err(),
        SplitError::SplitIdentityMismatch {
            declared: SplitDeclaration {
                name: String::from("fixture-split"),
                version: 2,
                role: SplitRole::Tuning,
            },
            catalog_name: String::from("fixture-split"),
            catalog_version: 1,
        }
    );

    // A holdout manifest given tuning seeds is outside its declared split.
    let tuning_seed_in_holdout = manifest_with(
        "fixture-split",
        1,
        SplitRole::Holdout,
        vec![SeedPair::matched(1)],
    );
    assert_eq!(
        catalog
            .validate_experiment(&tuning_seed_in_holdout)
            .unwrap_err(),
        SplitError::SeedOutsideDeclaredSplit {
            pair: SeedPair::matched(1),
            declared_role: SplitRole::Holdout,
            found_role: SplitRole::Tuning,
        }
    );
}

#[test]
fn validate_tuning_accepts_only_declared_tuning_pairs() {
    let catalog = catalog();
    assert_eq!(
        catalog.validate_tuning(&[SeedPair::matched(2), SeedPair::matched(1)]),
        Ok(())
    );

    assert_eq!(
        catalog.validate_tuning(&[]).unwrap_err(),
        SplitError::InvalidTuningRequest {
            reason: "request must contain at least one seed pair",
        }
    );
    assert_eq!(
        catalog
            .validate_tuning(&[SeedPair::matched(1), SeedPair::matched(1)])
            .unwrap_err(),
        SplitError::InvalidTuningRequest {
            reason: "request contains a duplicate seed pair",
        }
    );
    assert_eq!(
        catalog
            .validate_tuning(&[SeedPair::matched(4)])
            .unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::matched(4),
            requested_role: SplitRole::Tuning,
        }
    );
    assert_eq!(
        catalog
            .validate_tuning(&[SeedPair::matched(3)])
            .unwrap_err(),
        SplitError::SeedOutsideDeclaredSplit {
            pair: SeedPair::matched(3),
            declared_role: SplitRole::Tuning,
            found_role: SplitRole::Qualification,
        }
    );
    assert_eq!(
        catalog
            .validate_tuning(&[SeedPair::matched(42)])
            .unwrap_err(),
        SplitError::UndeclaredSeed {
            pair: SeedPair::matched(42),
            declared_role: SplitRole::Tuning,
        }
    );
    assert_eq!(
        catalog
            .validate_tuning(&[SeedPair::independent(4, 77)])
            .unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::independent(4, 77),
            requested_role: SplitRole::Tuning,
        }
    );
    let mismatched = SeedPair {
        control_seed: 1,
        intervention_seed: 2,
        matching: SeedMatching::MatchedExogenous,
    };
    assert_eq!(
        catalog.validate_tuning(&[mismatched]).unwrap_err(),
        SplitError::InvalidSeedPair { pair: mismatched }
    );
}

#[test]
fn tuning_authorization_is_bound_to_the_sealed_catalog() {
    let catalog = catalog();
    let authorization = catalog
        .authorize_tuning(&[SeedPair::matched(2), SeedPair::matched(1)])
        .unwrap();
    assert_eq!(authorization.catalog_digest(), catalog.digest());
    assert_eq!(
        authorization.pairs(),
        &[SeedPair::matched(1), SeedPair::matched(2)]
    );
    assert!(authorization.is_tuning_only());
    assert_eq!(catalog.verify_authorization(&authorization), Ok(()));
    assert!(catalog.authorize_tuning(&[SeedPair::matched(4)]).is_err());

    // Same name and version but different sealed seeds produce a different
    // digest; the old authorization is stale.
    let reshaped = SplitCatalog::new(
        "fixture-split",
        1,
        vec![SeedPair::matched(1), SeedPair::matched(2)],
        vec![SeedPair::matched(3), SeedPair::matched(10)],
        vec![SeedPair::matched(4)],
    )
    .unwrap();
    assert_ne!(catalog.digest(), reshaped.digest());
    assert_eq!(
        reshaped.verify_authorization(&authorization).unwrap_err(),
        SplitError::StaleAuthorization {
            expected: reshaped.digest().to_owned(),
            found: authorization.catalog_digest().to_owned(),
        }
    );
}

#[test]
fn fixture_catalog_helper_uses_declared_roles() {
    let tuning = vec![SeedPair::matched(1)];
    let fixture = common::fixture_catalog(tuning);
    let manifest = fixture_manifest(
        SplitRole::Tuning,
        fixture.pairs_for(SplitRole::Tuning).to_vec(),
    );
    assert_eq!(fixture.validate_experiment(&manifest), Ok(()));
    assert_eq!(
        fixture
            .validate_tuning(&[SeedPair::matched(10_001)])
            .unwrap_err(),
        SplitError::SeedOutsideDeclaredSplit {
            pair: SeedPair::matched(10_001),
            declared_role: SplitRole::Tuning,
            found_role: SplitRole::Qualification,
        }
    );
    assert_eq!(
        fixture
            .validate_tuning(&[SeedPair::matched(10_002)])
            .unwrap_err(),
        SplitError::HoldoutTuningViolation {
            pair: SeedPair::matched(10_002),
            requested_role: SplitRole::Tuning,
        }
    );
}
