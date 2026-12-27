//! A checker whose `main` forgot to check would pass everything, and its unit tests would
//! not notice. We run the built programs on input that they must refuse.
#![cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};
use std::{env, fs};

fn run(program: &str, args: &[&str]) -> Output {
    Command::new(program).args(args).output().unwrap()
}

#[test]
fn checkers_refuse_missing_input() {
    let stage = env!("CARGO_BIN_EXE_check_stage");
    let portable = env!("CARGO_BIN_EXE_portable-check");
    let margins = env!("CARGO_BIN_EXE_margins");
    // The same programs succeed when we ask for nothing to be checked.
    for (program, args) in [(stage, &["--help"][..]), (portable, &["--help"]), (margins, &[])] {
        assert!(run(program, args).status.success(), "{program}");
    }
    for (program, args, code) in [
        (stage, &["/no/such/stage"][..], 1),
        (portable, &["--results", "/no/such/results"], 2),
        (margins, &["--checkout", "/no/such/checkout"], 1),
        (margins, &["/no/such/checkout"], 1),
        (margins, &["--unknown", "/no/such/checkout"], 1),
    ] {
        let output = run(program, args);
        assert_eq!(output.status.code(), Some(code), "{program} {args:?}: {output:?}");
    }
}

/// The errors of the statement check when `lake` accepts every proof but only `kernels` report.
fn statement_errors(name: &str, kernels: &[&str]) -> String {
    let tools = env::temp_dir().join(format!("{name}-lake-{}", std::process::id()));
    fs::create_dir(&tools).unwrap();
    let accepted = kernels.iter().map(|kernel| format!("'{kernel} kernel accepts the solution'")).collect::<Vec<_>>().join(" ");
    let lake = tools.join("lake");
    fs::write(&lake, format!("#!/bin/sh\nprintf '%s\\n' {accepted}\n")).unwrap();
    fs::set_permissions(&lake, fs::Permissions::from_mode(0o755)).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_check_statement"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("PATH", format!("{}:{}", tools.display(), env::var("PATH").unwrap()))
        .output()
        .unwrap();
    fs::remove_dir_all(tools).unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{errors}");
    errors.into_owned()
}

#[test]
fn the_statement_check_needs_every_kernel_and_a_rejected_weaker_statement() {
    let kernels = ["Lean paranoid", "lean4lean", "nanoda", "con-leche", "con-ron", "Lean default"];
    let errors = statement_errors("silent-kernel", &kernels[1..]);
    assert!(errors.contains("expected [\"Lean paranoid kernel accepts the solution\""), "{errors}");
    // With all six, the original passes, so the check must stop at the first weaker statement.
    let errors = statement_errors("accepting", &kernels);
    assert!(errors.contains("| original statements |"), "{errors}");
    assert!(errors.contains("lake comparator: expected exit 1"), "{errors}");
}

#[test]
fn the_mutation_audit_fails_without_a_run_to_read() {
    let output = Command::new(env!("CARGO_BIN_EXE_mutation-audit"))
        .arg("/no/such/outcomes.json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8(output.stdout).unwrap().contains("::error::/no/such/outcomes.json"));
}
