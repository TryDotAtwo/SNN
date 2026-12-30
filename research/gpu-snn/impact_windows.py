"""Which direction changes the onset of a response? Read the recorded matrices only."""
import collections
import csv
import gzip
import statistics
import sys


def examine(prefix):
    with open(prefix + '.csv') as f:
        rows = {(int(x['source']), int(x['mode'])): x for x in csv.DictReader(f)}
    n = len({s for s, m in rows})
    sources = {s for s, m in rows if m == 0}
    hist = [collections.Counter() for _ in range(5)]
    completion = [[] for _ in hist]
    changed = [collections.Counter() for _ in range(2)]
    to_self = [[] for _ in hist]
    g = collections.Counter()
    def record(i, r):
        # Compare the first symbols that differ for three sequences:
        # A = intact, B = live loss, C = loss with one direction replayed.
        # The minimum of d(A,B), d(A,C), d(B,C) occurs at least twice.
        # Missing (zero) means equality throughout the observed window.
        if not r:
            return
        assert set(r) == set(range(5)) and i in sources
        sources.remove(i)
        generation = int(rows[i, 0]['generation'])
        g[generation] += 1
        for m, times in r.items():
            lag = [x - generation for x in times if x]
            assert len(lag) == int(rows[i, m]['reached'])
            hist[m].update(lag)
            if len(lag) == n:
                completion[m].append(max(lag))
            if times[i]:
                to_self[m].append(times[i] - generation)
        for side in (1, 2):
            out = changed[side-1]
            for ab, ac, bc in zip(r[0], r[side], r[side+2]):
                if ab == ac == bc:
                    out['three' if ab else 'none'] += 1
                elif ab == ac:
                    assert ab and (not bc or ab < bc)
                    out['same_first_later' if bc else 'same_series'] += 1
                elif ab == bc:
                    assert ab and (not ac or ab < ac)
                    out['live_earlier' if ac else 'live_only'] += 1
                else:
                    assert ac == bc and ac and (not ab or ac < ab)
                    out['held_earlier' if ab else 'held_only'] += 1
    with gzip.open(prefix+'-first.csv.gz','rt') as f:
        assert next(f).rstrip().split(',') == ['source','mode'] + list(map(str, range(n)))
        series = {}
        last = None
        for line in f:
            a,b,x = line.rstrip().split(',', 2)
            s,m = int(a),int(b)
            if s != last:
                record(last,series)
                last,series = s,{}
            assert m not in series
            series[m] = list(map(int,x.split(',')))
            assert len(series[m]) == n
        record(last,series)
    assert not sources
    for time,count in sorted(g.items()):
        print('GENERATION',n,time,count,sep=',')
    for m,h in enumerate(hist):
        for time,count in sorted(h.items()):
            print('ONSET',n,m,time,count,sep=',')
        for name,values in [('EVERY',completion[m]),('RETURN',to_self[m])]:
            if values:
                print(name,n,m,len(values),min(values),statistics.median(values),max(values),sep=',')
            else:
                print(name,n,m,0,sep=',')
    for i,c in enumerate(changed):
        for what,count in sorted(c.items()):
            print('TRIPLE',n,i+1,what,count,sep=',')


if __name__ == '__main__':
    for prefix in sys.argv[1:]:
        examine(prefix)
