//! First-order derivatives and bitwise Schwarz checks for the fixed reducer.
//! We keep the 0.9.4 Hessian-vector product recipe and pins independent.
use super::*;

pub(super) const VERSION: &str = "0.9.5";
pub(super) const WHEEL: &str = "2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2";
pub(super) const OBSERVER: &str =
    "768f8f0bdc20ba6e54608f3dee8134b6ce5a22d864b8c303c85bb58fb1a919b5";
const KIND: &str = "weighted_channel_mean_derivatives";

fn weighted_case_specs() -> Vec<WeightedCaseSpec> {
    let tiny = f64::from_bits(3);
    let weight_only = |id, m: Vec<f64>, w: Vec<f64>| WeightedCaseSpec {
        id,
        vm: vec![vec![0.0; m.len()]],
        vw: vec![vec![1.0; w.len()]],
        expect_exact_zero: m.iter().all(|x| *x == m[0]),
        hessian_check: HessianCheckMode::None,
        m: vec![m],
        w: vec![w],
    };
    // Translating every modulation by the same amount gives a unit JVP.
    let translate = |id, m: Vec<f64>, w: Vec<f64>| WeightedCaseSpec {
        id,
        vm: vec![vec![1.0; m.len()]],
        vw: vec![vec![0.0; w.len()]],
        expect_exact_zero: false,
        hessian_check: HessianCheckMode::FullFinite,
        m: vec![m],
        w: vec![w],
    };
    vec![
        weight_only("constant-single", vec![25.6], vec![tiny]),
        weight_only("constant-pair", vec![25.6; 2], vec![tiny; 2]),
        weight_only("opposing-terms", vec![0.0, 2.0], vec![1e-320; 2]),
        translate("unequal-pair", vec![1.0, 2.0], vec![1.0, 2.0]),
        translate("unequal-triple", vec![1.2, 3.4, 2.1], vec![0.8, 1.5, 2.3]),
    ]
}

pub(super) fn recipe() -> Vec<u8> {
    let cases: Vec<_> = weighted_case_specs()
        .iter()
        .map(|s| s.input(KIND))
        .collect();
    let mut bytes = serde_json::to_vec(&json!({"schema": RECIPE_SCHEMA, "cases": cases})).unwrap();
    bytes.push(b'\n');
    bytes
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Derivatives {
    id: String,
    kind: String,
    forward: F64Obs,
    grad_m: Vec<Vec<F64Obs>>,
    grad_w: Vec<Vec<F64Obs>>,
    jvp: F64Obs,
    hessian: Option<Vec<Vec<F64Obs>>>,
}

fn verify_row(row: &Derivatives, spec: &WeightedCaseSpec) -> Result<(), String> {
    let id = spec.id;
    if row.id != id || row.kind != KIND {
        return Err(format!(
            "expected {id} ({KIND}), got {} ({})",
            row.id, row.kind
        ));
    }
    let (mean, gm, gw) = weighted_mean_vjp_oracle(&spec.m, &spec.w);
    let ordinary = spec.hessian_check == HessianCheckMode::FullFinite;
    let tolerance = if ordinary { 1e-12 } else { 0.0 };
    check_oracle_f64(&format!("{id}.forward"), &row.forward, mean, tolerance)?;
    check_matrix_oracle(&format!("{id}.grad_m"), &row.grad_m, &gm, tolerance, false)?;
    // Opposing terms have individually unrepresentable weight gradients. The
    // direction scales both weights together, so the combined JVP is zero.
    check_matrix_oracle(
        &format!("{id}.grad_w"),
        &row.grad_w,
        &gw,
        tolerance,
        spec.expect_exact_zero,
    )?;
    if !ordinary {
        check_exact_pos_zero(&format!("{id}.jvp"), &row.jvp)?;
        if row.hessian.is_some() {
            return Err(format!("{id}: unexpected Hessian"));
        }
        return Ok(());
    }
    check_oracle_f64(&format!("{id}.jvp"), &row.jvp, 1.0, tolerance)?;
    let hess = row
        .hessian
        .as_ref()
        .ok_or_else(|| format!("{id}: missing Hessian"))?;
    let expected = weighted_mean_hessian_oracle(&spec.m, &spec.w);
    let label = format!("{id}.hessian");
    check_matrix_oracle(&label, hess, &expected, tolerance, false)?;
    let decoded: Vec<Vec<_>> = hess
        .iter()
        .map(|r| r.iter().map(|x| x.decode(&label)).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    verify_bitwise_hessian_symmetry(&label, &decoded)
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("weighted-check requires the pinned release wheel and observer".into());
    }
    let obs: AutogradEdgesObservation<Derivatives> =
        records::decode(buf.as_bytes()).map_err(|e| format!("invalid derivative observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION_SCHEMA || obs.recipe_sha256 != sha {
        return Err(format!(
            "expected {OBSERVATION_SCHEMA} and weighted recipe {sha}"
        ));
    }
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        &resolve_cli_provenance(opts)?,
        PinPolicy::WeightedRelease,
    )?;
    let specs = weighted_case_specs();
    if obs.results.len() != specs.len() {
        return Err(format!(
            "expected {} weighted cases, got {}",
            specs.len(),
            obs.results.len()
        ));
    }
    for (row, spec) in obs.results.iter().zip(&specs) {
        verify_row(row, spec)?;
    }
    Ok(format!(
        "PASS {} weighted derivative cases on pinned release wheel {WHEEL}, observer {OBSERVER}, installation {PINNED_INSTALLATION_HELPER_SHA256}, recipe {sha}, Python {}, torch {}",
        specs.len(),
        obs.python,
        obs.torch
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_substituted_wheel_and_observer() {
        let mut cli = ProvenanceInput {
            wheel_sha256: Some(WHEEL.into()),
            observer_sha256: Some(OBSERVER.into()),
            installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
        };
        let verify = |input: &ProvenanceInput| {
            verify_provenance(
                VERSION,
                None,
                None,
                input,
                PinPolicy::WeightedRelease,
            )
        };
        verify(&cli).unwrap();
        assert!(
            verify_provenance(PINNED_VERSION, None, None, &cli, PinPolicy::WeightedRelease)
                .unwrap_err()
                .contains("torch2fmodel_version mismatch")
        );
        cli.wheel_sha256 =
            Some("e8ead8c463b9357d0e18efb0abb847fcc230f6bcb6526660eee403bd5acf2525".into());
        assert!(verify(&cli).unwrap_err().contains("wheel_sha256 mismatch"));
        cli.wheel_sha256 = Some(PINNED_WHEEL_SHA256.into());
        assert!(verify(&cli).unwrap_err().contains("wheel_sha256 mismatch"));
        cli.wheel_sha256 = Some(WHEEL.into());
        cli.observer_sha256 = Some(PINNED_OBSERVER_SHA256.into());
        assert!(
            verify(&cli)
                .unwrap_err()
                .contains("observer_sha256 mismatch")
        );
    }

    fn expected_row(spec: &WeightedCaseSpec) -> Derivatives {
        let (f, gm, gw) = weighted_mean_vjp_oracle(&spec.m, &spec.w);
        let (_, jvp, _, _) = weighted_mean_jvp_oracle(&spec.m, &spec.w, &spec.vm, &spec.vw);
        Derivatives {
            id: spec.id.into(),
            kind: KIND.into(),
            forward: F64Obs::from_f64(f),
            grad_m: encode_mat(&gm),
            grad_w: encode_mat(&gw),
            jvp: F64Obs::from_f64(jvp),
            hessian: (spec.hessian_check == HessianCheckMode::FullFinite)
                .then(|| encode_mat(&weighted_mean_hessian_oracle(&spec.m, &spec.w))),
        }
    }

    #[test]
    fn a_positional_derivative_is_not_evidence() {
        let good = serde_json::to_string(&AutogradEdgesObservation {
            schema: OBSERVATION_SCHEMA.into(),
            recipe_sha256: format!("{:x}", Sha256::digest(recipe())),
            python: "3.12".into(),
            torch: "test".into(),
            torch2fmodel_version: VERSION.into(),
            wheel_sha256: None,
            observer_sha256: None,
            results: weighted_case_specs().iter().map(expected_row).collect(),
        })
        .unwrap();
        let mut opts = parse_check_args(&[
            "--wheel-sha256",
            WHEEL,
            "--observer-sha256",
            OBSERVER,
            "--installation-sha256",
            PINNED_INSTALLATION_HELPER_SHA256,
        ])
        .unwrap();
        opts.pin_policy = PinPolicy::WeightedRelease;
        check(&opts, &good).unwrap();
        let bad = records::positional::<AutogradEdgesObservation<Derivatives>>(
            &good,
            "/results/0/jvp",
            &["value", "bits", "kind"],
        );
        assert!(check(&opts, &bad).unwrap_err().contains("named fields"));
    }

    #[test]
    fn check_actual_derivative_fields_and_ulp_asymmetry() {
        for spec in weighted_case_specs() {
            let mut row = expected_row(&spec);
            verify_row(&row, &spec).unwrap();
            if let Some(h) = &mut row.hessian {
                let entry = &mut h[0][spec.m[0].len()];
                *entry = F64Obs::from_f64(f64::from_bits(entry.value.unwrap().to_bits() + 1));
                assert!(
                    verify_row(&row, &spec)
                        .unwrap_err()
                        .contains("bitwise Schwarz symmetry")
                );
            } else {
                row.jvp = F64Obs::from_f64(-0.0);
                assert!(
                    verify_row(&row, &spec)
                        .unwrap_err()
                        .contains("jvp: expected exact +0.0")
                );
                if spec.expect_exact_zero {
                    row.jvp = F64Obs::from_f64(0.0);
                    row.grad_w[0][0] = F64Obs::from_f64(-0.0);
                    assert!(
                        verify_row(&row, &spec)
                            .unwrap_err()
                            .contains("grad_w[0][0]: expected exact +0.0")
                    );
                }
            }
        }
    }
}
