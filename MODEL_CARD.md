# Model card: DentalVision AI

## Models
| Task | Weights started from | Chosen on validation |
|---|---|---|
| Tooth numbering (FDI, 32 classes) | YOLO11n, COCO-pretrained | YOLO11n |
| Impacted, caries, periapical lesion, deep caries | YOLO11s, COCO-pretrained | YOLO11s |

## Intended use
Learning and research demonstration of a dental object-detection pipeline.

## Out of scope
Diagnosis, screening, treatment or implant planning, triage, any use on patients, and any commercial use.

## Performance
Tooth numbering mAP@0.5 0.953 (95% CI 0.937 to 0.970), 95 test images.
Abnormalities mAP@0.5 0.502 (95% CI 0.452 to 0.575), 102 test images.
Average precision by finding: impacted 0.874, deep caries 0.408, caries 0.408, periapical lesion 0.317.

## Limitations
- Many caries are missed. A negative output means nothing.
- Few periapical lesions to learn from and to test on.
- No external validation. Performance on other machines, clinics or populations is unknown, including Nigerian patients.
- No patient IDs, so one patient could still appear in two splits.
- No age, sex or ethnicity information, so subgroup performance cannot be checked.
- Attaching an FDI number to a finding (by box overlap) has not been scored. The two tasks were split separately, so scoring it needs a split shared by both.
- Implants, crowns and bridges are not classes; implants can be mistaken for teeth.

## Before any real use
External validation on locally collected radiographs with ethics approval, comparison with dentists' reading, and regulatory review.

## Monitoring, if it were ever deployed
Track how often clinicians overrule each finding, changes in image source and quality, and re-score a labelled sample at fixed intervals.

## Environment
Python 3.13, PyTorch 2.11, Ultralytics 8.4.236, Tesla T4. Seed 42.
