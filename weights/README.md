# Pretrained weights

The weight files are attached to the GitHub release [v1.0](https://github.com/ganeshjagdale14/LiteLS-3D/releases/tag/v1.0).
Download them into this folder.

| File | Network | Parameters | SHA-256 |
|---|---|---|---|
| `litels3d_localizer.pt` | localization network | 77,213 | `12efb8cc640922f125677d667499c2fef2c22ec000d3d5225be35356da989691` |
| `litels3d_segmenter_seed0.pt` | segmentation network, run 1 | 1,051,568 | `f15aed67b26c7bcf5cfc563a906a73e925e7fba008ff7fe86ff50ab7ea9f336c` |
| `litels3d_segmenter_seed1.pt` | segmentation network, run 2 | 1,051,568 | `55d48569d3da17836af44d35d3cde6104828e2d00892a62242a0aaa7b2f4b00f` |
| `litels3d_segmenter_seed2.pt` | segmentation network, run 3 | 1,051,568 | `7cbce5ee0356c0d812bef5f4edaa7087bc89332a0231ff8c1bc3960f222609ee` |

Check a download with `sha256sum <file>` (Linux), `shasum -a 256 <file>` (macOS) or
`Get-FileHash <file>` (Windows PowerShell). The models were trained on BraTS 2023 adult glioma data and are
for research use only.
