"""Sequential detector queue. Each child owns the GPU until it exits."""
import argparse
import ctypes
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml


@contextmanager
def awake():
    kernel = ctypes.windll.kernel32
    if not kernel.SetThreadExecutionState(0x80000001):
        raise OSError("Unable to inhibit system sleep")
    try:
        yield
    finally:
        kernel.SetThreadExecutionState(0x80000000)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",default="configs/training.yaml")
    args=parser.parse_args()
    plan=yaml.safe_load(Path(args.plan).read_text())
    status=Path("logs/queue.status")
    failures=[]
    with awake():
        for stage in plan["stages"]:
            name=stage["name"]
            done=Path("runs")/name/"complete.json"
            if done.exists():
                continue
            status.write_text(f"Running {name}; log logs/{name}.log\n")
            command=[sys.executable,"-u",stage["script"],"--name",name,*map(str,stage["args"])]
            with Path(f"logs/{name}.log").open("a") as f:
                result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:
                failures.append(name)
            else:
                done.write_text(json.dumps(stage))
        status.write_text(f"Queue finished. Failed stages: {failures}\n")
    return bool(failures)


if __name__=="__main__":
    sys.exit(main())
