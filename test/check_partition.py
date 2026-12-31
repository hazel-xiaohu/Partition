"""Single-rank symbolic smoke test. No input dataset or GPU device required."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import tempfile


EXE = Path(__file__).resolve().with_name("PanguLU_output_matrices")
N = 4101


def write_matrix(path):
    with path.open("x") as out:
        print("%%MatrixMarket matrix coordinate real general", file=out)
        print(N, N, 3 * N - 2, file=out)
        for i in range(1, N + 1):
            if i > 1:
                print(i, i - 1, -1, file=out)
            print(i, i, 4, file=out)
            if i < N:
                print(i, i + 1, -1, file=out)


def run(directory, algorithm=None, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PANGULU_PARTITION_")}
    path = directory / ((algorithm or "default") + ".csv")
    env.update(PANGULU_PARTITION_UNIFORM_AUDIT_ONLY="1",
               PANGULU_PARTITION_PTR_AUDIT=str(path), OMP_NUM_THREADS="2")
    if algorithm:
        env["PANGULU_PARTITION_ALGORITHM"] = algorithm
    if algorithm and algorithm.startswith("greedy_backward"):
        env.update(PANGULU_PARTITION_MODEL_MODE="exact", PANGULU_PARTITION_BACKWARD_MODEL="v4_2")
    result = subprocess.run([str(EXE), "-F", "example.mtx", *args], cwd=directory,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=60)
    print(result.stdout, end="")
    result.check_returncode()
    if f"algorithm={algorithm or 'greedy'} " not in result.stdout:
        raise RuntimeError("Expected partition algorithm did not run")
    with path.open(newline="") as f:
        ptr = [int(row["ptr"]) for row in csv.DictReader(f)]
    if not ptr or ptr[0] != 0 or ptr[-1] != N or any(a >= b for a, b in zip(ptr, ptr[1:])):
        raise ValueError(f"Invalid partition for {algorithm}: {ptr}")
    return ptr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-example", type=Path, metavar="PATH",
                        help="write the example Matrix Market file and exit")
    args = parser.parse_args()
    if args.write_example:
        write_matrix(args.write_example)
        return
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        write_matrix(directory / "example.mtx")
        run(directory)
        if run(directory, "no_merge") != [0, 2048, 4096, N]:
            raise ValueError("Unexpected base slabs or tail")
        reference = run(directory, "greedy_backward")
        if run(directory, "greedy_backward_cached") != reference:
            raise ValueError("Cached and reference boundaries differ")
        if run(directory, "dp", "-N", "1", "-P", f"0,2000,{N}") != [0, 2000, N]:
            raise ValueError("Manual partition was not applied")
    print("Partition symbolic checks passed")


if __name__ == "__main__":
    main()
