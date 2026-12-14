# Data card: DENTEX

- **Source:** https://huggingface.co/datasets/ibrahimhamamci/DENTEX (Hamamci et al., arXiv:2305.19112)
- **Licence:** CC BY-NC-SA 4.0
- **Content:** panoramic radiographs with hierarchical labels (quadrant, tooth number, diagnosis)
- **Used here:** the training archive's two enumeration subsets. Numbering: 634 images. Abnormalities: 678 images with at least one labelled box.

| Split | Numbering | Abnormalities |
|---|---|---|
| Train | 444 | 475 |
| Validation | 95 | 101 |
| Test | 95 | 102 |

The files in each split are listed in `results/*_split.json`.

## Things to know
- No patient identifiers, demographics or acquisition settings are used or available to this project.
- Abnormality labels are much more common for caries than for periapical lesions.
- The dataset itself is not copied into this repository; only figures adapted from a few images.
