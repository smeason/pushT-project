"""Stop one identified training process after a completed checkpoint evaluation."""

import argparse
import json
import re
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--process-created", type=float, required=True)
    parser.add_argument("--target-step", type=int, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    log_path = run_dir / "stdout.log"
    status_path = run_dir / "stop_at_checkpoint_status.json"

    def status(state, **extra):
        status_path.write_text(json.dumps({
            "state": state, "target_step": args.target_step, "pid": args.pid,
            **extra,
        }, indent=2) + "\n", encoding="utf-8")

    try:
        process = psutil.Process(args.pid)
        if abs(process.create_time() - args.process_created) > 0.01:
            raise RuntimeError("Training PID was reused; refusing to stop it")
        command = process.cmdline()
        if not any(run_dir.name in argument for argument in command):
            raise RuntimeError("Training command does not match the requested run")
        status("waiting")
        while process.is_running():
            contents = log_path.read_text(encoding="utf-8", errors="replace")
            matches = re.findall(r"(?m)^step=([\d,]+)/[\d,]+ .*?eval_success=(\d+)/(\d+)", contents)
            if matches:
                step_text, successes, episodes = matches[-1]
                step = int(step_text.replace(",", ""))
                if step >= args.target_step:
                    if not (run_dir / "latest.pt").is_file():
                        raise RuntimeError("Completed evaluation has no latest checkpoint")
                    children = process.children(recursive=True)
                    # The log line is emitted only after the checkpoint is saved.
                    process.terminate()
                    for child in children:
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    _, alive = psutil.wait_procs([process, *children], timeout=10)
                    for survivor in alive:
                        try:
                            survivor.kill()
                        except psutil.NoSuchProcess:
                            pass
                    _, still_alive = psutil.wait_procs(alive, timeout=5)
                    if still_alive:
                        raise RuntimeError(f"Could not stop process IDs: {[p.pid for p in still_alive]}")
                    status("stopped", checkpoint_step=step,
                           evaluation_successes=int(successes),
                           evaluation_episodes=int(episodes))
                    return
            time.sleep(0.25)
        status("training_exited_before_target")
    except Exception as exc:
        status("error", error=str(exc))
        raise


if __name__ == "__main__":
    main()
