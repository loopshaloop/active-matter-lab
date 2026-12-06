# The Implementation of the Active Matter and Vicsek Model on Hexbugs

Ohad Cohen, Abigail Sommer, Sara P. Gandelman — Department of Physics and Astronomy, Tel Aviv University.

## Abstract

We filmed self-propelled Hexbug robots from above in five experiments: a single Hexbug, groups of 4–20 Hexbugs in a circular arena, 10 Hexbugs in an arena split by a straight or a funnel-shaped barrier, and Hexbugs pushing one or two chiral gears. This repository holds the code that extracts positions and angles from the videos, the extracted data, and the analysis that produces every figure, table and number in the paper.

## Folder layout

Every experiment has its own folder with three subfolders:

- `code` – a `track_*` script that extracts data from the videos into `raw_data`, and an analysis script that reads `raw_data` and writes the figures and values to `results`.
- `raw_data` – the extracted data.
- `results` – the figures and values used in the paper.

The analysis scripts need only `raw_data`. The videos are not in the repository because of their size; the `track_*` scripts expect them in a folder named `videos` at the top level of the repository. `tracking/` holds the code shared by more than one experiment.

## Shared (`tracking/`)

| File | Description | Input | Output |
|---|---|---|---|
| `single_basics.ipynb` | Position of the single Hexbug (sections 1, 2). | single-Hexbug video | Hexbug position |
| `red_stickers.py` | Positions of the red stickers (sections 3, 4). | a video frame | sticker positions |

## 1. Mean squared displacement (Fig. 1)

| File | Description | Input | Output |
|---|---|---|---|
| `msd.py` | MSD, power-law exponents α = 1.77 and 1.03, crossover time 1.66 s. | `raw_data/hexbug_1_circles.csv` | `MSD.png` (Fig. 1), `msd_hexbug_1.csv`, `msd_values.txt` |

`raw_data` also holds `hexbug_3_circles.csv` and `hexbug_4_circles.csv`, two more single-Hexbug runs that are not shown in the paper. `python msd.py hexbug_3` (or `hexbug_4`) analyses them and writes to `results/hexbug_3/`. The fit windows are the ones chosen for Hexbug 1.

## 2. Orientation autocorrelation (Fig. 2)

| File | Description | Input | Output |
|---|---|---|---|
| `angle_correlation.py` | Orientation autocorrelation and its errors, ω = 0.82 rad/s, τ_c = 1.16 s, τ_p = 0.84 s. | `raw_data/hexbug_1_circles.csv` | `angle_cor_8.png` (Fig. 2), `angle_correlation_hexbug_1_M8.csv`, `angle_correlation_values.txt` |

As in section 1, `python angle_correlation.py hexbug_3` (or `hexbug_4`) runs the same analysis on the other two Hexbugs.

## 3. Number fluctuations (Fig. 3)

| File | Description | Input | Output |
|---|---|---|---|
| `track_hexbugs.py` | Hexbug positions and arena centre in every frame. | `videos/<N>_hexbugs.mp4` | `raw_data/<N>_hexbugs_circles.csv`, `raw_data/<N>_hexbugs_arena.csv` |
| `number_fluctuations.py` | ⟨ΔN²⟩/⟨N⟩ against ⟨N⟩ for each density, with errors. | `raw_data/*_circles.csv`, `raw_data/*_arena.csv` | `F_lines.png` (Fig. 3), `F_n.csv` |

## 4. Symmetric and funnel barriers (Fig. 4, Table I)

| File | Description | Input | Output |
|---|---|---|---|
| `track_stickers.py` | Number of Hexbugs on each side of the barrier in every frame; arena images. | `videos/half_half_10_hexbugs.mp4`, `videos/funnel_10_hexbugs.mp4` | `raw_data/<run>_stickers_only_counts_all.csv`, `results/arena_symmetric.png`, `results/arena_funnel.png` (Fig. 4a, 4c) |
| `imbalance.py` | (N_R − N_L)/N_tot over time and its mean: 0.12 ± 0.07 (symmetric), 0.67 ± 0.08 (funnel). | `raw_data/*_stickers_only_counts_all.csv` | `symmetric_half_half_10_hexbugs.png`, `asymmetric_funnel_10_hexbugs.png` (Fig. 4b, 4d), `imbalance_values.txt`, `<run>_stickers_only_counts.csv` |

## 5. Ratchet gears

| File | Description | Input | Output |
|---|---|---|---|
| `track_gears.py` | Gear angle in every frame. | `videos/ratchet.mp4`, `videos/2_ratchet.mp4` | `raw_data/ratchet_angle.csv`, `raw_data/2_ratchet_angle.csv` |
| `ratchet_rate.py` | Total rotation angle and mean angular velocity (0.43 rad/s), with errors. | `raw_data/*ratchet_angle.csv` | `ratchet_values.txt` |

## Requirements

Python 3 with `numpy`, `pandas`, `matplotlib` and `opencv-python`.
