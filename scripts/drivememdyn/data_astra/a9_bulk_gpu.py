"""A9.6 single-A100 export. Reuse the unchanged A9.5 tensor/model path."""
import os
import sys
import time
import uuid
from pathlib import Path

import a9_bulk as bulk
import a9_pilot_gpu as old_gpu
from a9_bulk_cpu import guard, no_active_workers
from a9_pilot_cpu import invocation, lock
from catalog_tables import require


def main():
    require(len(sys.argv) == 2, "Use a9_bulk_gpu.py RUN_DIR")
    out = Path(sys.argv[1])
    guard(out, gpu=True)
    with lock(out):
        tick = time.monotonic()
        try:
            no_active_workers(out)
            if not (out / "manifest.json").exists():
                require({p.name for p in out.iterdir()} <= {"control.json", "pilot.lock"} |
                        {"worker-" + str(n) + ".lock" for n in range(64)},
                        "Unowned nonempty bulk directory; use a fresh run")
            control = bulk.control_file(out)
            context = bulk.input_context(bulk.pilot.gpu.PACKAGE, control)
            expected = bulk.pilot.gpu.runtime_pins(Path.cwd(), context)
            from a9_bulk_cpu import environment
            environment(context)
            manifest = bulk.identity(context, out)
            pin = bulk.pilot.bound_manifest(out, manifest, create=True)
            private = out / ("gpu-private-" + uuid.uuid4().hex)
            private.mkdir()
            for name in ("tmp", "cache"):
                (private / name).mkdir()
            os.environ.update(TMPDIR=str(private / "tmp"), XDG_CACHE_HOME=str(private / "cache"),
                              MPLCONFIGDIR=str(private / "cache/matplotlib"))
            tokens = [e["point"]["token"] for e in context["episodes"]]
            bulk.pilot.registry(out, "infer", tokens)
            old_gpu.infer(out, context, expected, pin)
            require(bulk.input_context(bulk.pilot.gpu.PACKAGE, control) == context, "Inputs changed")
            require(bulk.identity(context, out) == manifest, "Source changed")
            bulk.pilot.gpu.runtime_pins(Path.cwd(), context)
            bulk.pilot.gpu.photo_pins(bulk.pilot.gpu.PACKAGE, context)
            bulk.pilot.cpu.loaded_sources(Path.cwd(), expected)
            for token in tokens:
                dest = bulk.pilot.accepted(out, "infer", token, pin)
                require(dest is not None, "Missing inference")
                bulk.pilot.verify_inference(dest, token)
            invocation(out, "infer", tick, 0, episodes=len(tokens))
            print("A9.6 INFERENCE PASS: %d / %d; NO scoring" %
                  (len(tokens), len(tokens)*256), flush=True)
        except BaseException:
            invocation(out, "infer", tick, 1)
            raise


if __name__ == "__main__":
    main()
