// The boundary replay runs on a hosted Linux runner with pinned toolchains.
package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
)

func run(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	return cmd.Run()
}

func check(verify bool) error {
	if os.Getenv("GITHUB_ACTIONS") != "true" {
		return fmt.Errorf("run the boundary workflow on GitHub Actions for the Rust and Lean toolchains")
	}
	if err := run("sha256sum", "--strict", "--check", "formal/inputs.sha256"); err != nil {
		return err
	}
	if err := fixtures(); err != nil {
		return err
	}
	if !verify {
		return nil
	}
	if err := run("lean", "-DwarningAsError=true", "formal/lean/PcmBounds.lean"); err != nil {
		return err
	}
	return rejectEqualityMutant()
}

func fixtures() error {
	cmd := exec.Command("cargo", "test", "--locked", "--offline", "--manifest-path", "formal/rust/Cargo.toml", "--test", "boundaries", "--", "--format", "pretty", "--test-threads=1")
	out, err := cmd.CombinedOutput()
	fmt.Print(string(out))
	if err != nil {
		return err
	}
	for _, name := range []string{"strict_equality", "later_hit_in_the_first_active_block"} {
		if !bytes.Contains(out, []byte("test "+name+" ... ok")) {
			return fmt.Errorf("missing passing witness %s", name)
		}
	}
	return nil
}

// A broken build or unrelated failed test cannot satisfy the negative control.
func rejectEqualityMutant() error {
	dir, err := os.MkdirTemp("", "pcm-mutant-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	for _, file := range []string{"Cargo.toml", "Cargo.lock", "src/lib.rs", "tests/boundaries.rs"} {
		data, err := os.ReadFile(filepath.Join("formal/rust", file))
		if err != nil {
			return err
		}
		if file == "src/lib.rs" {
			// The separate short-prefix branch also compares the sum. Leave it intact.
			old := []byte("\n    sum > THRESHOLD\n")
			if bytes.Count(data, old) != 1 {
				return fmt.Errorf("expected exactly one strict threshold")
			}
			data = bytes.Replace(data, old, []byte("\n    sum >= THRESHOLD\n"), 1)
		}
		dest := filepath.Join(dir, file)
		if err := os.MkdirAll(filepath.Dir(dest), 0700); err != nil {
			return err
		}
		if err := os.WriteFile(dest, data, 0600); err != nil {
			return err
		}
	}
	cmd := exec.Command("cargo", "test", "--offline", "--locked", "--test", "boundaries", "--", "--exact", "strict_equality")
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err == nil || !bytes.Contains(out, []byte("equality at 200 must be inactive")) || !bytes.Contains(out, []byte("0 passed; 1 failed")) {
		return fmt.Errorf("expected equality witness to reject the mutant, got %v\n%s", err, out)
	}
	fmt.Println("The equality witness rejected the inclusive threshold.")
	return fixtures()
}

func main() {
	if len(os.Args) != 2 {
		os.Exit(2)
	}
	switch os.Args[1] {
	case "help":
		fmt.Println("make test runs the offline Rust fixtures in CI. make verify (or check) adds Lean and a mutation control. Deployment is unavailable.")
	case "test", "verify":
		if err := check(os.Args[1] == "verify"); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	default:
		fmt.Fprintln(os.Stderr, "No deployment path is configured")
		os.Exit(2)
	}
}
