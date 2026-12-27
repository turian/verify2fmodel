//! The rules for judging mutation tests. `src/bin/mutation-audit.rs` applies them, and so
//! does `scripts/mutants.rs` in verify2fmodel.
use std::collections::BTreeMap;

/// cargo-mutants reports any failed build as unviable, including a killed compiler.
/// Healthy runs have stayed under 7%, so more than a tenth fails.
pub fn unviable_problem(unviable: usize, total: usize) -> Option<String> {
    (unviable.saturating_mul(10) > total)
        .then(|| format!("{unviable} of {total} mutants did not compile"))
}

/// Match the changes that survived with the reviewed ones, one for one. A new survivor
/// fails, and so does a reviewed one that no longer survives.
pub fn survivor_problems<'a>(
    mut survived: BTreeMap<String, i64>,
    reviewed: impl Iterator<Item = &'a str>,
) -> Vec<String> {
    for line in reviewed {
        *survived.entry(line.into()).or_default() -= 1;
    }
    survived
        .into_iter()
        .filter(|&(_, n)| n != 0)
        .map(|(name, n)| {
            if n > 0 {
                format!("UNEXPECTED survivor (x{n}): {name}")
            } else {
                format!("STALE expectation (x{}): {name}", -n)
            }
        })
        .collect()
}
