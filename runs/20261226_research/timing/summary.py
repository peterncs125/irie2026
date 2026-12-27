"""Summarize measured stage times. Run from anywhere using the standard library."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

rows = defaultdict(dict)
with (Path(__file__).resolve().parents[1] / 'timing.csv').open() as f:
    for row in csv.DictReader(f):
        stage, qid = row['stage'], row['query_id']
        if qid in rows[stage]:
            raise ValueError((stage, qid))
        rows[stage][qid] = float(row['seconds']), int(row['total_MiB'])
if set(rows) != {'7b', 'lab', 'dense', 'glimmer', 'clap', 'pe'}:
    raise ValueError('Missing stage')
seconds = {}
memory = {}
for stage, records in rows.items():
    if set(records) != {f'test_{i:03}' for i in range(1,11)}:
        raise ValueError(stage)
    seconds[stage] = mean(t for t, m in records.values())
    memory[stage] = max(m for t, m in records.values()) / 1024
    print(f'{stage:10} {seconds[stage]:.3f} s/post  {memory[stage]:.1f} GiB')
print(f'Sequential estimate {sum(seconds.values()):.3f} s/post')
print(f'Largest observed stage {max(memory.values()):.1f} GiB')
