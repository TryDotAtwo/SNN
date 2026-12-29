"""Summarize public paired timing logs. All intervals are observed ranges."""
import csv
import itertools
import sys
from pathlib import Path
from statistics import median


def span(values):
    if not values:
        return "-"
    return "/".join("%.6g" % x for x in [min(values), median(values), max(values)])


def summarize(path):
    wall, mhz, cycles, widths, times = {}, {}, {}, {}, {}
    with Path(path).open() as fp:
        for row in csv.reader(fp):
            if not row:
                continue
            if row[0] == "TRIALS":
                k, ticks, n = map(int, row[1:4])
            if row[0] == "ARM":
                widths[int(row[1])] = int(row[3])
            if row[0] == "GRAPH":
                neurons = int(row[5])
            if row[0] != "PAIR" or int(row[1]) < 0:
                continue
            r, a = int(row[1]), int(row[2])
            us, host, clock = map(float, row[3:])
            times.setdefault(a, {})[r] = us
            wall.setdefault(a, []).append(host)
            if clock:
                cycles.setdefault(a, []).append(us * clock / ticks)
                mhz.setdefault(a, []).append(clock)
    for a in sorted(times):
        if set(times[a]) != set(range(n)) or len(wall[a]) != n:
            raise ValueError(f"Incomplete or duplicated rounds in {path}, arm {a}")
        rate = [neurons*ticks/(1e6*t) for t in times[a].values()]
        print("DIST", k, a, widths[a], len(mhz.get(a, [])), span(rate),
              span(mhz.get(a, [])), span(cycles.get(a, [])), span(wall[a]))
    for a, b in itertools.combinations(sorted(times), 2):
        print("RATIO", k, a, b, span([times[b][r]/times[a][r] for r in times[a]]))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        summarize(name)
