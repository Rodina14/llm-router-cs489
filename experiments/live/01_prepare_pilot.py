import csv
import random

from pathlib import Path
from collections import Counter, defaultdict

SEED = 42
SAMPLES_PER_TASK = 10

SOURCE = Path("dataset/prepared/validation.csv")
OUTPUT = Path("dataset/live/pilot.csv")

random.seed(SEED)

with SOURCE.open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames
    rows = list(reader)

groups = defaultdict(list)

for row in rows:
    groups[row["task"]].append(row)

pilot = []

for task, samples in sorted(groups.items()):

    selected = random.sample(
        samples,
        SAMPLES_PER_TASK
    )

    pilot.extend(selected)

random.shuffle(pilot)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=columns
    )

    writer.writeheader()
    writer.writerows(pilot)

assert len(pilot) == 30
assert len({row["sample_id"] for row in pilot}) == 30

print("Pilot samples:", len(pilot))
print("Random seed:", SEED)

print("\nTask distribution:")

for task, count in Counter(
    row["task"] for row in pilot
).items():

    print(task, ":", count)

print("\nExpected LLM requests:", len(pilot) * 2)

print("Saved to:", OUTPUT)
