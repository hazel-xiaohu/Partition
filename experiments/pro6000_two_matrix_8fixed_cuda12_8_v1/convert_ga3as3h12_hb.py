#!/usr/bin/env python3
"""Convert the local symmetric Harwell-Boeing Ga3As3H12 to Matrix Market."""
from array import array
from pathlib import Path

SOURCE = Path("/output/superlu_dist-9.1.0/RUB/Ga3As3H12.rb")
TARGET = Path("/output/Partition/artifacts/case_study16_candidate_download_20260814/matrices/Ga3As3H12.mtx")


def fields(stream, count, width, cast):
    seen = 0
    while seen < count:
        line = stream.readline()
        if not line:
            raise EOFError(f"expected {count} fields, found {seen}")
        for start in range(0, len(line.rstrip("\n")), width):
            token = line[start:start + width].strip()
            if token:
                yield cast(token.replace("D", "E").replace("d", "e"))
                seen += 1
                if seen == count:
                    return


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    temporary = TARGET.with_suffix(".mtx.tmp")
    with SOURCE.open("r", encoding="ascii") as source:
        title = source.readline().rstrip()
        source.readline()
        shape = source.readline().split()
        matrix_type, nrows, ncols, nnz = shape[0], *map(int, shape[1:4])
        formats = source.readline().split()
        if matrix_type.lower() != "rsa" or nrows != ncols:
            raise ValueError(f"unexpected HB matrix contract: {shape}")
        pointers = array("q", fields(source, ncols + 1, 8, int))
        rows = array("i", fields(source, nnz, 6, int))
        values = fields(source, nnz, 24, float)
        if pointers[0] != 1 or pointers[-1] != nnz + 1:
            raise ValueError("invalid one-based CSC pointers")
        with temporary.open("w", encoding="ascii", buffering=8 << 20) as target:
            target.write("%%MatrixMarket matrix coordinate real symmetric\n")
            target.write(f"% converted from {title}\n")
            target.write(f"{nrows} {ncols} {nnz}\n")
            entry = 0
            for column in range(1, ncols + 1):
                stop = pointers[column] - 1
                while entry < stop:
                    target.write(f"{rows[entry]} {column} {next(values):.16e}\n")
                    entry += 1
            if entry != nnz:
                raise ValueError(f"wrote {entry} entries, expected {nnz}")
    temporary.replace(TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
