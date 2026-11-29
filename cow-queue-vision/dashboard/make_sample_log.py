"""Generate a synthetic occupancy log (dashboard/sample/occupancy.csv) so the dashboard
can be explored without a camera. Pattern: two milking sessions a day (~04:30 and ~16:30),
the queue fills quickly and drains over about two hours. Clearly synthetic, demo only.
"""
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(7)
OUT = Path(__file__).resolve().parent / "sample" / "occupancy.csv"
OUT.parent.mkdir(exist_ok=True)

start = (datetime.now() - timedelta(days=14)).replace(hour=0, minute=0, second=0, microsecond=0)
end = datetime.now().replace(second=0, microsecond=0)
herd = 42
rows = []
t = start
while t <= end:
    h = t.hour + t.minute / 60
    level = 0.0
    for session in (4.5, 16.5):
        jitter = random.Random(f"{t.date()}-{session}").uniform(-20, 20) / 60  # start varies ±20 min per day
        dt = h - (session + jitter)
        if -0.4 <= dt <= 2.6:
            fill = 1 / (1 + math.exp(-(dt + 0.15) * 9))          # fast arrival
            drain = max(0.0, 1 - max(0.0, dt - 0.35) / 2.1) ** 1.3  # gradual milking
            level = max(level, fill * drain)
    weekend = t.weekday() >= 5
    cows = herd * level * (0.9 if weekend else 1.0) + random.gauss(0, 1.2)
    if level < 0.02:
        cows = random.choice([0, 0, 0, 0, 1, 2]) if 7 <= t.hour <= 20 else 0
    night = t.hour < 6 or t.hour >= 19
    conf = max(0.2, min(0.95, random.gauss(0.55 if night else 0.82, 0.06)))
    rows.append([t.isoformat(timespec="seconds"), max(0, round(cows)), round(conf, 3), ""])
    t += timedelta(minutes=5)

with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "cows", "mean_confidence", "s3_key"])
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT}")
