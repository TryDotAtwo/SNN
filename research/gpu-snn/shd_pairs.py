"""Report paired changes on the same SHD clips. Python 3.10+, no dependencies.

Use the separate, per-call correctness bits. The throughput pass under
asynchronous communication can produce different results. Correct vs
incorrect does not identify changes between two incorrect labels.
"""
import argparse
import csv
from pathlib import Path


def read(table):
    rows = []
    with table.open(newline="") as stream:
        for row in csv.DictReader(stream):
            bits = tuple((int(c, 16) >> j) & 1
                         for c in row["correct_hex"] for j in range(4))
            n = int(row["samples"])
            if len(bits) != 4*((n+3)//4) or sum(bits[:n]) != int(row["single_correct"]):
                raise ValueError(f"invalid single-example data at {table} order {row['order']}")
            rows.append((int(row['order']), int(row['mask']), bits[:n]))
    return rows


def compare(u, v):
    bins = [0]*4
    for x, y in zip(u, v, strict=True):
        bins[2*x+y] += 1
    return bins[3], bins[2], bins[1], bins[0], bins[2]-bins[1]


def analyze(directory):
    for name in ["clocked", "subsets"]:
        rows = read(directory / (name+".csv"))
        # Two full-network rows, one outside the randomized order.
        first, *randomized = rows
        base = dict((m,z) for _,m,z in randomized)
        if len(base) != len(randomized) or first[1] != 31 or first[0] != 0:
            raise ValueError("expected a reference followed by randomized interventions")
        print(name, "order_u mask_u mask_v both only_u only_v neither net")
        for order, mask, z in rows:
            if mask == 31:
                for other in sorted(base):
                    if mask != other or order == 0:
                        print("pair", order, mask, other, *compare(z, base[other]))
        # Repeatable factorial contrasts. In a reduced table leave the
        # unavailable cells out, never interpolate a missing result.
        print(name, "bridge_mask regional_without_loop regional_with_loop interaction")
        for mask in [0, 2, 4, 6]:
            cells = [mask | extra for extra in (0, 24, 1, 25)]
            if all(i in base for i in cells):
                a,b,c,d = [sum(base[i]) for i in cells]
                print("regional", mask, b-a, d-c, (d-c)-(b-a))
        for flag in (1, 2, 4, 6, 8, 16, 24):
            for k in sorted(base):
                if not flag & k and k | flag in base:
                    print("factor", flag, k | flag, k, *compare(base[k | flag], base[k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with clocked.csv and subsets.csv")
    analyze(parser.parse_args().directory)
