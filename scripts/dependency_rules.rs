//! What `scripts/dependencies.rs` allows in this repository only. That file is the same in
//! turian/verifyzimtohrli, which has its own rules here.
use super::full_commit;
use serde_json::Value;

/// Actions that we follow at a commit, whether or not it has a release.
pub const FOLLOWED_BY_COMMIT: &[&str] = &[];

/// A called workflow may check out the candidate its caller names. We accept that only
/// where torch2fmodel is the caller and must name one, no other event can supply it, and
/// the same job runs the `bundle` reader for torch2fmodel. That reader refuses a
/// `source_sha` other than the full commit of the calling run.
pub fn candidate_ref(step: &Value, job: &Value, on: &Value) -> bool {
    const PRODUCT: &str = "github.repository == 'turian/torch2fmodel'";
    // The two workflows run the reader from different directories.
    const BUNDLE: [&str; 2] = [
        r#"cd "$RUNNER_TEMP/replay" && "$GITHUB_WORKSPACE/verifier/target/debug/bundle""#,
        "$GITHUB_WORKSPACE/target/debug/bundle",
    ];
    let source = &on["workflow_call"]["inputs"]["source_sha"];
    let dispatched = on["workflow_dispatch"]["inputs"]
        .as_object()
        .is_some_and(|inputs| inputs.keys().any(|k| k.eq_ignore_ascii_case("source_sha")));
    if source["required"] != true
        || source.get("default").is_some()
        || dispatched
        || step["with"]["repository"] != "turian/torch2fmodel"
    {
        return false;
    }
    let bundled = job["steps"].as_array().is_some_and(|steps| {
        steps.iter().any(|step| {
            step["if"] == PRODUCT
                && step.get("continue-on-error").is_none()
                && step["env"]["CANDIDATE"] == "${{ toJSON(inputs) }}"
                && step["run"]
                    .as_str()
                    .is_some_and(|run| BUNDLE.contains(&run))
        })
    });
    let Some(reference) = step["with"]["ref"].as_str() else {
        return false;
    };
    // Any other caller skips the reader, so it must skip this checkout or get our commit.
    bundled
        && if reference == "${{ inputs.source_sha }}" {
            step["if"] == PRODUCT
        } else {
            reference
                .strip_prefix("${{ ")
                .and_then(|s| s.strip_prefix(PRODUCT))
                .and_then(|s| s.strip_prefix(" && inputs.source_sha || '"))
                .and_then(|s| s.strip_suffix("' }}"))
                .is_some_and(full_commit)
        }
}

#[cfg(test)]
mod tests {
    use crate::{Inventory, yaml};

    #[test]
    fn only_a_called_workflow_checks_out_the_named_candidate() {
        const CALLED: &str = include_str!("../.github/workflows/verify-candidate.yml");
        const ODAQ: &str = include_str!("../.github/workflows/odaq.yml");
        const INPUT: &str = "source_sha: {type: string, required: true}";
        let refused = |good: &str, from: &str, to: &str| {
            assert!(good.contains(from), "nothing to plant: {from}");
            let error = Inventory::default()
                .workflow(&good.replacen(from, to, 1))
                .unwrap_err();
            assert!(error.to_string().contains("full commit"), "{from} -> {to}");
        };
        for good in [CALLED, ODAQ] {
            Inventory::default().workflow(good).unwrap();
            refused(good, INPUT, "source_sha: {type: string}");
            refused(good, INPUT, "source_sha: {type: string, required: false}");
            refused(
                good,
                INPUT,
                "source_sha: {type: string, required: true, default: main}",
            );
            refused(good, "CANDIDATE: ${{ toJSON(inputs) }}", "CANDIDATE: '{}'");
            refused(good, "target/debug/bundle\"\n", "target/debug/other\"\n");
        }
        refused(CALLED, "run: cd \"$RUNNER_TEMP/replay\" && ", "run: echo ");
        refused(
            ODAQ,
            "run: \"$GITHUB_WORKSPACE/target/debug/bundle",
            "run: \"echo $GITHUB_WORKSPACE/target/debug/bundle",
        );
        // Only here is the command a plain YAML scalar that can take a suffix.
        refused(CALLED, "target/debug/bundle\"\n", "target/debug/bundle\" || true\n");
        for input in ["source_sha", "Source_SHA"] {
            refused(
                ODAQ,
                "  workflow_dispatch:\n    inputs:\n",
                &format!(
                    "  workflow_dispatch:\n    inputs:\n      {input}: {{type: string, default: main}}\n"
                ),
            );
        }
        const GUARD: &str = "github.repository == 'turian/torch2fmodel' && ";
        let start = CALLED
            .find(&format!("${{{{ {GUARD}inputs.source_sha || '"))
            .unwrap();
        let fallback = CALLED[start..].lines().next().unwrap();
        // Without the guard, any caller could name a branch and skip the reader.
        let unguarded = fallback.replace(GUARD, "");
        let other_caller = fallback.replace("torch2fmodel", "other");
        let branch = format!("${{{{ {GUARD}inputs.source_sha || 'main' }}}}");
        let moving = format!("${{{{ {GUARD}inputs.source_sha || github.ref }}}}");
        for bad in [
            unguarded.as_str(),
            &other_caller,
            &branch,
            &moving,
            "${{ inputs.source_sha }}",
            "${{ inputs.ref }}",
        ] {
            refused(CALLED, fallback, bad);
        }
        // The same holds when `workflow_call` is the only event.
        let mut called_only = yaml(CALLED).unwrap();
        called_only["on"]
            .as_object_mut()
            .unwrap()
            .retain(|event, _| event == "workflow_call");
        let called_only = serde_json::to_string(&called_only).unwrap();
        Inventory::default().workflow(&called_only).unwrap();
        for bad in [unguarded.as_str(), "${{ inputs.source_sha }}"] {
            refused(&called_only, fallback, bad);
        }
        let conditional = "        if: *candidate\n        uses: actions/checkout@";
        refused(ODAQ, conditional, "        uses: actions/checkout@");
        refused(ODAQ, conditional, "        if: always()\n        uses: actions/checkout@");
        let product = "repository: turian/torch2fmodel\n          ref: ${{ inputs.";
        refused(ODAQ, product, &product.replace("torch2fmodel", "other"));
    }
}
