#!/usr/bin/env python3
"""Bound Spark commands and record only public, non-model metadata by default."""
import datetime, json, os, pathlib, signal, subprocess, sys, time

def main():
    cap = int(os.environ['MAX_CYCLE_SECONDS'])
    root = pathlib.Path(__file__).resolve().parent.parent
    os.chdir(root)
    out = root / 'results'
    out.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    started = time.monotonic()
    code, timed_out = 2, False
    child = None
    def stop(signum, _):
        nonlocal code
        code = 128 + signum
        if child is not None:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, stop)
    try:
        if not sys.argv[1:]: raise ValueError('Missing Spark command')
        if os.environ.get('CUDA_DEVICE_MODALITY'):
            raise ValueError('Unset CUDA_DEVICE_MODALITY for the GB10 process')
        child = subprocess.Popen(sys.argv[1:], start_new_session=True)
        try: code = child.wait(timeout=max(0.1, cap - 3))
        except subprocess.TimeoutExpired:
            timed_out, code = True, 124
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
    finally:
        receipt = dict(schema_version=1, mode='spark_command', command=pathlib.Path(sys.argv[1]).name if sys.argv[1:] else None,
                       exit_code=code, timed_out=timed_out, deadline_seconds=cap,
                       elapsed_seconds=round(time.monotonic()-started, 3), is_real_model=None,
                       validation='See command-specific receipts; wrapper exit alone is not model qualification.',
                       throughput=None, multi_node='not_implemented', production_changes=None)
        (out / f'cycle-{stamp}.json').write_text(json.dumps(receipt, indent=2)+'\n')
        (out / 'latest.md').write_text(f'# Spark command\n\nExit: {code}. Timeout: {timed_out}.\n\nModel and throughput status: see command-specific receipts.\n')
        print(json.dumps(receipt), flush=True)
    return code
if __name__ == '__main__': sys.exit(main())
