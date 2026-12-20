//! CPU directional probes for three branches of the historical score.
use super::*;

pub(super) struct Sweep {
    id: &'static str,
    channels: usize,
    reference: Vec<f64>,
    estimate: Vec<f64>,
    direction: Vec<f64>,
}

pub(super) fn cases(input: &CanonicalInputs) -> [Sweep; 3] {
    let n = input.mono_len;
    let left = seeded_direction(n, 40);
    let right = seeded_direction(n, 44);
    let stereo = |l: f64, r: f64| -> Vec<f64> {
        left.iter()
            .map(|x| x * l)
            .chain(right.iter().map(|x| x * r))
            .collect()
    };
    let mut impulse = vec![0.0; n];
    impulse[25 * 1024 + 512] = 1.0;
    let mut both = impulse.clone();
    both.resize(2 * n, 0.0);
    both[n + 25 * 1024 + 153] = 1.0;

    let mut tail = input.mono_dir_rademacher.clone();
    tail[..27 * 1024].fill(0.0);
    let noise: Vec<_> = left.iter().map(|v| v * 0.2).collect();
    [
        Sweep {
            id: "stereo-pooling",
            channels: 2,
            reference: stereo(0.2, 0.2),
            estimate: stereo(0.18, 0.23),
            direction: both,
        },
        Sweep {
            id: "clipped-ceiling",
            channels: 1,
            estimate: noise.iter().map(|v| v * 0.99).collect(),
            reference: noise,
            direction: impulse,
        },
        Sweep {
            id: "integer-db-jump",
            channels: 1,
            reference: input.mono_ref.clone(),
            estimate: input.mono_est.iter().map(|v| v * 0.25).collect(),
            direction: tail,
        },
    ]
}

impl Sweep {
    pub(super) fn recipe(&self) -> Value {
        json!({
            "id": self.id,
            "kind": "directional_sweep",
            "channels": self.channels,
            "samples": self.reference.len() / self.channels,
            "channel_dim": (self.channels == 2).then_some(-2),
            "chunk_frames": 16,
            "reference_f64le_hex": encode_f64le_hex(&self.reference),
            "estimate_f64le_hex": encode_f64le_hex(&self.estimate),
            "direction_f64le_hex": encode_f64le_hex(&self.direction),
            "steps_f64_bits": STEPS.map(encode_f64_bits_hex),
            "include_feature_decomposition": false,
            "descent_step_bits": null,
        })
    }

    pub(super) fn check(&self, case: &CaseObs) -> Result<(), String> {
        let CaseObs::DirectionalSweep(obs) = case else {
            return Err(format!("expected directional sweep {}", self.id));
        };
        if obs.id != self.id {
            return Err(format!("unexpected sweep inventory for {}", self.id));
        }
        let expected = if self.id == "integer-db-jump" {
            Verdict::BranchUnstable
        } else {
            Verdict::Agreement
        };
        let (probe, gradient, _) = check_directional_case(
            obs,
            &self.reference,
            &self.estimate,
            &self.direction,
            self.id == "stereo-pooling",
            expected,
        )?;
        for row in &obs.rows {
            let b = &row.observation.branch;
            if b.channels != self.channels
                || b.frames != [0, 28]
                || b.chunk_frames != 16
                || !b.ste_clamped_indices.is_empty()
            {
                return Err(format!("{}: unexpected frame or clamp trace", self.id));
            }
        }
        let b = &probe.original.branch;
        match self.id {
            "stereo-pooling" => {
                // The right channel wins probability in all bands. Steps
                // choose the left in seven bands and the right elsewhere.
                if b.score_clip_regime != ScoreClipRegime::Interior
                    || !b.channel_p_winner.bytes().all(|v| v == b'0')
                    || b.channel_q_winner.matches('1').count() != 7
                    || b.channel_q_winner.contains('2')
                    || gradient
                        .chunks_exact(self.reference.len() / 2)
                        .any(|g| peak_amplitude(g) == 0.0)
                {
                    return Err(
                        "stereo-pooling: expected distinct p/q winners and two active gradients"
                            .into(),
                    );
                }
            }
            "clipped-ceiling" => {
                if b.score_clip_regime != ScoreClipRegime::AboveHundred
                    || gradient.iter().any(|&x| x != 0.0)
                    || probe
                        .differences
                        .iter()
                        .any(|d| d.slope != 0.0 || d.minus.raw_score == d.plus.raw_score)
                {
                    return Err(
                        "clipped-ceiling: expected changing raw scores and a flat clipped gradient"
                            .into(),
                    );
                }
            }
            "integer-db-jump" => {
                // Zero-based frame 27 and band 71. A zero margin or some
                // unrelated branch change cannot satisfy this witness.
                let expected = FirstChange {
                    field: "trunc_db",
                    index: 27 * BASIC_BANDS + 71,
                    original: json!(19),
                    perturbed: json!(20),
                };
                for d in &probe.differences[..2] {
                    if d.plus_diff.first_change.as_ref() != Some(&expected)
                        || d.minus.branch.trunc_db != b.trunc_db
                    {
                        return Err(format!(
                            "integer-db-jump: h={} expected {expected:?}, got {:?}",
                            d.h, d.plus_diff.first_change
                        ));
                    }
                }
                for d in &probe.differences[2..] {
                    if !probe.original.stable_with(&d.minus) || !probe.original.stable_with(&d.plus)
                    {
                        return Err("integer-db-jump: expected stable fine steps".into());
                    }
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}
