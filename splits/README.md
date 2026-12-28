# Data split

`brats2023_gli_split.json` lists the BraTS 2023 GLI case identifiers of the training (876), validation (188)
and test (187) sets used in the paper. It was created once by shuffling the sorted list of case folders with
`random.Random(42)` and cutting it at 70/15/15% (`scripts/make_split.py`), and was then kept fixed for every
experiment, including nnU-Net. The test cases were not used for training any model.
