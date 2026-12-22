# stos baseline on #2877 (copied from the organisers' pull request, not rerun by us)

Source: https://github.com/ScrollPrize/villa/pull/2877 (head commit 50f8c08abb7d54591c480c5f530b42198c31b09a, state open,
read 19.12.2026), its results table for stos-25.57m-linear-fs4.pt on the default six 5 mm tiles (60,213 points):

| segment | points | ink | stos 2.403 µm point | stos 2.403 µm band max | stos 9.366 µm point | stos 9.366 µm band max (±4) | Reader V3 |
|---|---|---|---|---|---|---|---|
| w00 | 30,905 | 0.240 | 0.546 | 0.599 | 0.503 | 0.495 | 0.914 |
| auto_grown …896 | 18,750 | 0.326 | 0.643 | 0.683 | 0.562 | 0.550 | 0.879 |
| auto_grown …405 | 10,558 | 0.236 | 0.525 | 0.548 | 0.586 | 0.592 | 0.830 |
| mean | | | 0.571 | 0.610 | 0.550 | 0.546 | 0.875 |

Our harness uses the same points (bench/bench0841.py segment_points, the strict supervision ∩ validation tiles) and the
same ±4 band at 9.366 µm; the point counts per segment are identical (docs/metrics_2877.json "n").
