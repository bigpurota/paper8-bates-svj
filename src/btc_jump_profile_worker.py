"""CPU shard worker with optional draw timings and audited v1 CPU portability."""

import argparse
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from numpy._core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__

from . import btc_jump_inference as inference
from . import btc_jump_profile_shards as shards
from .fit_progress import read_checked, write_checked

# These CPUID bits advertise AES and carry-less integer multiplication.
# Neither is a numerical dispatch target in the pinned NumPy build.
_CRYPTO_FEATURES = {"VAES", "VPCLMULQDQ"}


def _portable_runtime(actual, frozen):
    if actual == frozen:
        return actual, []
    if actual["cuda"] is not None or frozen["cuda"] is not None:
        raise ValueError("Only the frozen CPU worker supports host portability")
    dispatched = set(__cpu_baseline__) | set(__cpu_dispatch__)
    different = set(actual["simd"]) - set(frozen["simd"])
    compatible = different <= _CRYPTO_FEATURES and not different & dispatched
    normalized = actual | {"simd": sorted(set(actual["simd"]) - different)}
    if not compatible or normalized != frozen or actual["threading"]["OPENBLAS_CORETYPE"] != "Haswell":
        raise ValueError("CPU numerical runtime still differs after checking non-dispatched cryptographic flags")
    return normalized, sorted(different)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--timings", type=Path)
    if not argv or argv[0] != "worker":
        parser.error("The CPU adapter accepts only the stock worker subcommand")
    args, remainder = parser.parse_known_args(argv[1:])
    if "--cuda-device" in remainder or any(arg.startswith("--cuda-device=") for arg in remainder):
        parser.error("The CPU adapter never activates CUDA")
    try:
        frozen = read_checked(args.bundle / "plan.json")["runtime"]
        if frozen["cuda"] is not None:
            raise ValueError("The CPU adapter requires a frozen CPU plan")
        runtime, ignored = _portable_runtime(shards._runtime(None), frozen)
        print(f"CPU v1 runtime verified; non-dispatched cryptographic flags: {ignored}", flush=True)
        multiprocessing.set_start_method("fork")
        draw = inference._one_draw
        if args.timings is not None:
            args.timings.mkdir(parents=True, exist_ok=True)

        def measured(*draw_args):
            start = perf_counter()
            result = draw(*draw_args)
            if args.timings is not None:
                try:
                    share, seed = draw_args[1], draw_args[-1]
                    repetition = seed.spawn_key[-1] + 1
                    location = args.timings / f"{share:g}-{repetition:03d}.json"
                    write_checked(location, dict(repetition=repetition, q=share, seconds=perf_counter() - start,
                                  pid=os.getpid(), restricted_success=bool(result["restricted_success"]),
                                  free_success=bool(result["free_success"])))
                except Exception as error:
                    # Optional monitoring must never discard a completed draw.
                    print(f"Could not record draw timing: {error}", file=sys.stderr)
            return result

        with patch.object(shards, "_runtime", lambda _cuda: runtime), patch.object(inference, "_one_draw", measured):
            shards.main(["worker", "--bundle", str(args.bundle), *remainder])
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BTC profile CPU worker: {error}\n")


if __name__ == "__main__":
    main()
