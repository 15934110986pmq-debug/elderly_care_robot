#!/usr/bin/env python3
"""
Test runner with log capture and version tracking.

Usage:
    python run_test.py              # Run sim and capture logs
    python run_test.py --quick      # Quick syntax check only (no full run)
    python run_test.py --status     # Show test state without running
    python run_test.py --agent      # Run, then print instructions for log-monitor agent

The version tracking answers: "Has the previous version's fix been applied?"

Flow:
  1. Read fix-state.json -> see what commit was last tested, what fixes were applied
  2. Compare against current HEAD
  3. Run the simulation, capture ALL output to test_logs/last_run.log
  4. Report: all-clear, needs-fix, or fixes-pending-commit
"""

import subprocess
import sys
import os
import json
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "test_logs"
LOG_FILE = LOG_DIR / "last_run.log"
RUN_STATE_FILE = LOG_DIR / "run-state.json"
FIX_STATE_FILE = LOG_DIR / "fix-state.json"
SIM_SCRIPT = PROJECT_DIR / "sim_3d_standalone.py"


def ensure_dir():
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def git(*args):
    """Run a git command and return stripped stdout."""
    try:
        result = subprocess.run(
            ["git"] + list(args),
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except Exception as e:
        return f"<git error: {e}>"


def get_current_commit():
    return git("rev-parse", "HEAD")


def get_short_commit():
    return git("rev-parse", "--short", "HEAD")


def is_dirty():
    return git("status", "--porcelain") != ""


def read_json(path):
    """Read a JSON file, return {} if missing or corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def show_status():
    """Display the current test/fix state."""
    print("=" * 60)
    print("  TEST STATE - Elderly Care Robot Simulation")
    print("=" * 60)

    current = get_current_commit()
    short = get_short_commit()
    dirty = is_dirty()

    print(f"  Current commit : {short}")
    print(f"  Working tree   : {'DIRTY (uncommitted changes)' if dirty else 'clean'}")

    fix_state = read_json(FIX_STATE_FILE)
    if fix_state:
        tested = fix_state.get("tested_commit", "unknown")[:7]
        all_clear = fix_state.get("all_clear", False)
        errors = fix_state.get("errors_found", "?")
        fixes = fix_state.get("fixes_applied", [])
        analyzed = fix_state.get("analyzed_at", "unknown")

        print(f"  Last tested    : {tested}  (analyzed: {analyzed})")
        print(f"  Errors found   : {errors}")
        print(f"  Fixes applied  : {len(fixes)}")
        print(f"  All clear      : {'YES [OK]' if all_clear else 'NO [FIXES NEEDED]'}")

        if fixes:
            print(f"\n  Fix details:")
            for i, fix in enumerate(fixes, 1):
                print(f"    {i}. [{fix.get('error', '?')}]")
                print(f"       -> {fix.get('fix_summary', 'no detail')}")

        # Version tracking: has the previous version's fix been applied?
        print(f"\n  --- Version Tracking ---")
        if current.startswith(tested[:7]) or tested.startswith(current[:7]):
            if all_clear:
                print(f"  [OK] Same commit. Previous run was ALL CLEAR - no new issues.")
            elif fixes:
                print(f"  [WARN] Same commit. {len(fixes)} fix(es) were applied but NOT YET COMMITTED.")
                print(f"     Run 'python run_test.py' to re-test with fixes applied.")
            else:
                print(f"  [WARN] Same commit. Previous run had errors but no fixes recorded.")
        else:
            if all_clear:
                print(f"  [NEW] NEW commit since last all-clear test. Run 'python run_test.py' to verify.")
            elif fixes:
                print(f"  [OK] Previous version's fixes were applied (commit changed: {tested} -> {short}).")
                print(f"     Run 'python run_test.py' to test the new version.")
            else:
                print(f"  [INFO] Different commit. Previous test had errors. Run to re-evaluate.")
    else:
        print(f"  Last tested    : NEVER - no fix-state.json found")
        print(f"\n  --- Version Tracking ---")
        print(f"  [INFO] First run. Execute 'python run_test.py' to establish baseline.")

    print("=" * 60)


def run_simulation(timeout=15):
    """
    Run sim_3d_standalone.py and capture stdout + stderr to log file.
    The sim is a GUI app (Ursina), so we kill it after `timeout` seconds.
    Returns (returncode, log_path).
    """
    print(f"\n[runner] Launching {SIM_SCRIPT.name} ...")
    print(f"[runner] Timeout: {timeout}s  (GUI app - will auto-kill)")
    print(f"[runner] Log file: {LOG_FILE}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    # Write a header to the log file
    ensure_dir()
    timestamp = datetime.now(timezone.utc).isoformat()
    commit = get_current_commit()
    short = get_short_commit()

    header = (
        f"=== SIMULATION LOG ===\n"
        f"Timestamp : {timestamp}\n"
        f"Commit    : {commit}\n"
        f"Short     : {short}\n"
        f"Dirty     : {is_dirty()}\n"
        f"Command   : python {SIM_SCRIPT.name}\n"
        f"{'='*60}\n\n"
    )

    with open(LOG_FILE, "w", encoding="utf-8") as log:
        log.write(header)
        log.flush()

        try:
            proc = subprocess.Popen(
                [sys.executable, str(SIM_SCRIPT)],
                cwd=str(PROJECT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                bufsize=1,
            )

            start = time.time()
            lines = 0
            while True:
                # Check timeout
                if time.time() - start > timeout:
                    log.write(f"\n\n[runner] TIMEOUT ({timeout}s) -- terminating simulation.\n")
                    log.flush()
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break

                # Check if process exited
                if proc.poll() is not None:
                    # Drain remaining output
                    remaining = proc.stdout.read()
                    if remaining:
                        log.write(remaining)
                        lines += remaining.count("\n")
                    break

                try:
                    line = proc.stdout.readline()
                    if line:
                        log.write(line)
                        log.flush()
                        lines += 1
                        # Print first few lines to console so user sees progress
                        if lines <= 30:
                            print(f"  {line.rstrip()}")
                    else:
                        time.sleep(0.05)
                except Exception:
                    break

            elapsed = time.time() - start
            log.write(f"\n\n[runner] Simulation ended after {elapsed:.1f}s, {lines} lines captured.\n")

        except FileNotFoundError:
            log.write(f"FATAL: {sys.executable} not found or {SIM_SCRIPT} missing.\n")
            return -1, str(LOG_FILE)
        except Exception as e:
            log.write(f"FATAL: {e}\n")
            return -1, str(LOG_FILE)

    returncode = proc.returncode if 'proc' in dir() else -1
    print(f"[runner] Done. Return code: {returncode}, Lines: {lines}, Elapsed: {elapsed:.1f}s")
    return returncode, str(LOG_FILE)


def run_quick_check():
    """Syntax-check sim_3d_standalone.py without launching the GUI."""
    print(f"\n[quick] Syntax-checking {SIM_SCRIPT.name} ...")
    try:
        with open(SIM_SCRIPT, "r", encoding="utf-8") as f:
            source = f.read()
        compile(source, str(SIM_SCRIPT), "exec")
        print("[quick] [OK] Syntax OK")
        return 0
    except SyntaxError as e:
        print(f"[quick] [X] Syntax Error: {e}")
        return 1
    except FileNotFoundError:
        print(f"[quick] [X] File not found: {SIM_SCRIPT}")
        return 1


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Elderly Care Robot -- Test Runner with Version Tracking")
    parser.add_argument("--quick", action="store_true", help="Quick syntax check only")
    parser.add_argument("--status", action="store_true", help="Show test state without running")
    parser.add_argument("--agent", action="store_true", help="After running, print instructions for log-monitor agent")
    parser.add_argument("--timeout", type=int, default=15, help="Seconds before killing the GUI sim (default: 15)")
    args = parser.parse_args()

    # --- Status mode ---
    if args.status:
        show_status()
        return 0

    # --- Quick check ---
    if args.quick:
        return run_quick_check()

    # --- Full run ---
    ensure_dir()

    # 1. Record pre-run state
    current_commit = get_current_commit()
    fix_state = read_json(FIX_STATE_FILE)

    run_state = {
        "commit": current_commit,
        "short": get_short_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "previous_tested_commit": fix_state.get("tested_commit", None),
        "previous_all_clear": fix_state.get("all_clear", None),
        "previous_fixes_count": len(fix_state.get("fixes_applied", [])),
    }
    write_json(RUN_STATE_FILE, run_state)

    # 2. Show version tracking info
    print("=" * 60)
    print("  VERSION TRACKING")
    print("=" * 60)
    prev = fix_state.get("tested_commit", None)
    prev_clear = fix_state.get("all_clear", None)
    prev_fixes = len(fix_state.get("fixes_applied", []))

    if prev is None:
        print("  First run -- no previous test data.")
    elif current_commit[:7] == prev[:7]:
        print(f"  Same commit as last test ({current_commit[:7]}).")
        if prev_clear:
            print("  [OK] Previous run: ALL CLEAR. Re-running for verification.")
        elif prev_fixes > 0:
            print(f"  [WARN] Previous run: {prev_fixes} fix(es) applied to this commit.")
            print("  Running to verify fixes work...")
    else:
        print(f"  Commit changed: {prev[:7]} -> {current_commit[:7]}")
        if prev_fixes > 0:
            print("  [OK] Previous version's fixes WERE applied (new commit = new code).")
        else:
            print("  [INFO] Previous version had issues. Testing new version.")

    # 3. Quick syntax check first
    if run_quick_check() != 0:
        print("\n[X] Syntax check failed. Aborting full run.")
        return 1

    # 4. Run simulation with log capture
    rc, log_path = run_simulation(timeout=args.timeout)

    # 5. Summary
    print(f"\n{'='*60}")
    print(f"  RUN COMPLETE")
    print(f"{'='*60}")
    print(f"  Log saved to : {log_path}")
    print(f"  Return code  : {rc}")
    print(f"  Run state    : {RUN_STATE_FILE}")

    # Check if fix-state was updated (by log-monitor agent)
    new_fix_state = read_json(FIX_STATE_FILE)
    new_tested = new_fix_state.get("tested_commit", "")

    if new_tested and new_tested[:7] == current_commit[:7]:
        # log-monitor agent already analyzed this commit
        all_clear = new_fix_state.get("all_clear", False)
        errors = new_fix_state.get("errors_found", 0)
        fixes = len(new_fix_state.get("fixes_applied", []))
        print(f"\n  Agent analysis found:")
        print(f"  Errors  : {errors}")
        print(f"  Fixes   : {fixes}")
        print(f"  All clear: {'YES [OK]' if all_clear else 'NO [X] -- fixes needed'}")
    else:
        print(f"\n  [WAIT] Log not yet analyzed by log-monitor agent.")
        if args.agent:
            print(f"\n  To invoke the log-monitor agent, run:")
            print(f"  -> Agent(subagent_type='log-monitor', prompt='Analyze {LOG_FILE}')")
        else:
            print(f"  Run with --agent flag or manually invoke the log-monitor agent.")

    print(f"{'='*60}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
