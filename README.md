# DentalVision AI

Tooth numbering (FDI) and abnormality detection on panoramic dental radiographs (OPGs), using YOLO11 on the public DENTEX dataset.

**Research prototype. Not a medical device. Not for diagnosis or treatment.**

## Results

Scored once, on images held out from training and model choice. Metric: mean average precision at IoU 0.5 (mAP@0.5), with bootstrap 95% intervals over images.

| Task | Model | Test images | mAP@0.5 | 95% CI |
|---|---|---|---|---|
| Tooth numbering, 32 classes | YOLO11n | 95 | 0.953 | 0.937 to 0.970 |
| Abnormalities, 4 classes | YOLO11s (chosen on validation) | 102 | 0.502 | 0.452 to 0.575 |
| Abnormalities, 4 classes | YOLO11n (baseline) | 102 | 0.479 | 0.434 to 0.540 |

- **Tooth numbering works well.** The small baseline scored highest on validation (0.954 against 0.951), so the larger model was not used.
- **Abnormality detection is weak except for impacted teeth.** The larger model's test advantage is small and the two intervals overlap.

These are our own splits of the DENTEX training data, not the official DENTEX challenge test set, so they should not be compared with challenge leaderboards.

## What goes wrong

Counts at confidence 0.25 on the test images:

| Finding | Found, correct label | Missed entirely | Labelled as another finding |
|---|---|---|---|
| Impacted (112) | 97 | 11 | 4 |
| Caries (350) | 104 | 224 | 22 |
| Deep caries (105) | 43 | 41 | 21 |
| Periapical lesion (20) | 8 | 11 | 1 |

- About two in three carious teeth are missed, and there are 102 caries boxes with no matching label.
- Periapical lesions are rare (20 in the test set), so that score is very uncertain.
- In one of the hardest numbering images, mostly implants, the model numbered implants as if they were teeth.

![Abnormality average precision](docs/figures/disease/ap_per_class.png)
![Abnormality precision and recall](docs/figures/disease/precision_recall.png)
![Abnormality confusion matrix](docs/figures/disease/confusion_matrix.png)
![Baseline against larger model](docs/figures/disease/test_comparison.png)
![Hardest abnormality images](docs/figures/disease/worst_cases.jpg)
![Tooth numbering average precision](docs/figures/fdi/ap_per_class.png)
![Tooth numbering confusion matrix](docs/figures/fdi/confusion_matrix.png)
![Hardest tooth numbering images](docs/figures/fdi/worst_cases.jpg)

## Method

- **Data:** DENTEX labelled subsets. Numbering: 634 images, 18,095 boxes. Abnormalities: 678 images, 3,529 boxes.
- **Split:** 70/15/15, fixed before training. DENTEX has no patient IDs, so near-identical images (perceptual hash) are kept in the same split.
- **Models:** COCO-pretrained YOLO11n (baseline) and YOLO11s, image size 1280, up to 100 epochs with early stopping.
- **No mirroring:** horizontal flips are off because they would swap left and right tooth numbers.
- **Test set:** used once. Model choice used validation only.

Exploratory charts (training and validation images only) are in `docs/figures/`.

## Run it

The reported run used a Kaggle notebook with a Tesla T4: upload `dentalvision-ai.ipynb`, turn on GPU and internet, and run all cells. Locally:

```bash
pip install -r requirements.txt
python dentalvision.py --data /path/to/dentex --results results
pytest
```

A fresh run writes to `--results`. The code refuses to score a test set twice into the same folder.

## Licences and attribution

- **Code:** AGPL-3.0 (`LICENSE`), following Ultralytics YOLO.
- **Data:** [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX), Hamamci et al., [arXiv:2305.19112](https://arxiv.org/abs/2305.19112), CC BY-NC-SA 4.0.
- **Figures showing radiographs** are adapted from DENTEX (boxes drawn, images resized) and are shared under CC BY-NC-SA 4.0. Non-commercial use only.
- Trained weights are not distributed.

See also [MODEL_CARD.md](MODEL_CARD.md) and [DATA_CARD.md](DATA_CARD.md).

Built with AI assistance (Claude).
