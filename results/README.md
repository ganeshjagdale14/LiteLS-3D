# Per-case results

These are the per-case scores behind every table of the paper (case identifiers are the public BraTS IDs).
Layout and model names are described in `analysis/common.py`; `analysis/make_tables.py` rebuilds the tables.

| Folder | Content |
|---|---|
| `internal_test/<model>/voxel.csv` | Dice, HD95, Jaccard, sensitivity, specificity per region, 187 test cases |
| `internal_test/<model>/lesionwise_<none or cc200>.csv` | lesion-wise Dice and HD95, before and after the clean-up |
| `internal_test/<model>/voxel_gtbox.csv` | the same network with the ground-truth box (failure analysis) |
| `brats_africa/<model>/` | the 95 BraTS-Africa cases, no retraining |
| `missing_sequence/<model>/<sequence>/voxel.csv` | one sequence set to zero at test time |
| `cost/<model>.json` | parameters, GMACs, time and memory per case |
