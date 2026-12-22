# Traffic Sign Recognition with CNNs (GTSRB)

**Phase 3: Final Report and Presentation**  
Student: **[Your Name]**  
Course: **PW26 - SE-RE-SM01 Pattern Recognition**

This project classifies the 43 traffic sign classes of the German Traffic Sign Recognition Benchmark (GTSRB). It compares two CNNs:

| Model | Description |
|---|---|
| **Small CNN** | 3 convolutional blocks (Conv-BN-ReLU ×2 + max-pool), dropout, trained from scratch on 32×32 inputs (~0.8M parameters) |
| **ResNet-18** | ImageNet-pretrained ResNet-18, fine-tuned on 64×64 inputs (~11.2M parameters) |

## Research questions

1. What test accuracy does a compact CNN trained from scratch achieve on GTSRB?
2. Does a larger, ImageNet-pretrained ResNet-18 improve accuracy, and at what cost in parameters and training time?
3. Which traffic sign classes are most often confused, and why?

## Results

Fill this table in from `outputs/report/comparison_table.csv` after running the notebook.

| Model | Val acc (%) | Test acc (%) | Test macro F1 | Parameters | Train time |
|---|---|---|---|---|---|
| Small CNN | | | | 0.82M | |
| ResNet-18 (pretrained) | | | | 11.2M | |

## Method

1. **Data:** Kaggle GTSRB (`Train.csv`, `Test.csv`). The official test set (12,630 images) is used only for the final evaluation.
2. **Preprocessing:** each image is cropped to the sign's bounding box (ROI columns in the CSV), resized, and normalised. Training uses light brightness and contrast jitter. Images are never flipped, because flipping changes a sign's meaning.
3. **Validation split:** 15% of the training data, split **by physical sign track**. GTSRB has about 30 near-identical frames per physical sign, so a random split would leak frames into validation and inflate validation accuracy.
4. **Training:** Adam (lr 1e-3) with a cosine learning-rate schedule, cross-entropy loss, batch size 128. The weights from the epoch with the best validation accuracy are kept.
5. **Evaluation:** test accuracy, macro F1, per-class precision, recall and F1, and a confusion matrix.

## Repository contents

- `src/train.py`: trains and evaluates either model and writes curves, a confusion matrix, a classification report, metrics and a checkpoint.
- `src/compare.py`: builds the comparison table, the dataset table (CSV and LaTeX) and the report figures.
- `notebooks/phase3_gtsrb_kaggle.ipynb`: Kaggle notebook that runs both models and builds the report figures end to end.
- `web/traffic_sign_robustness_demo.html`: interactive demo explaining adversarial noise. It is illustrative only and does not run the model.
- `proposal.md`: the Phase 2 proposal.

## Reproduce

**Kaggle (recommended):** open the notebook, add the dataset `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`, switch on **GPU** and **Internet**, then click **Run All** (about 10–20 minutes).

**Locally:**

```bash
pip install -r requirements.txt
python src/train.py --data-root /path/to/gtsrb --model smallcnn --epochs 15 --output-dir outputs/smallcnn
python src/train.py --data-root /path/to/gtsrb --model resnet18 --epochs 10 --output-dir outputs/resnet18
python src/compare.py --data-root /path/to/gtsrb --runs outputs/smallcnn outputs/resnet18
```

Quick check on a small subset: add `--samples-per-class 20 --epochs 2`.

### Output files

| File | Used for (report section) |
|---|---|
| `report/dataset_table.tex`, `class_distribution.png`, `sample_images.png` | Dataset Description |
| `report/methodology.png` | Methodology figure |
| `<model>/curves.png`, `report/val_accuracy_comparison.png` | Training and validation curves |
| `<model>/confusion_matrix.png` | Confusion matrix |
| `<model>/classification_report.csv`, `report/per_class_f1_comparison.png` | Classification results table |
| `report/comparison_table.tex` | Comparison between models |
| `<model>/metrics.json` | Experimental Setup, plus the most-confused classes for the Discussion |

## Links

- Phase 3 Kaggle notebook source: https://github.com/umeshachuthram7-web/datadetectives/blob/main/notebooks/phase3_gtsrb_kaggle.ipynb (import this notebook into Kaggle and run it with GPU enabled)
- Previous Kaggle notebook: https://www.kaggle.com/code/umeshachuthramvelaga/notebook7faf7ee85f
- GitHub: https://github.com/umeshachuthram7-web/datadetectives
- Zenodo DOI: **[add after creating a GitHub release with Zenodo enabled]**

## Limitations and future work

- The inputs are low-resolution (32 or 64 px) and the training budget is short. Longer training and stronger augmentation could improve accuracy further.
- GTSRB images are cropped, centred signs, so the models are not tested on detection in full road scenes.
- The robustness study proposed in Phase 2 (FGSM and PGD attacks, adversarial training) is left as future work.

## References

- Stallkamp, J., Schlipsing, M., Salmen, J., and Igel, C. "The German Traffic Sign Recognition Benchmark: A multi-class classification competition." IJCNN, 2011.
- He, K., Zhang, X., Ren, S., and Sun, J. "Deep Residual Learning for Image Recognition." CVPR, 2016.
- Goodfellow, I. J., Shlens, J., and Szegedy, C. "Explaining and Harnessing Adversarial Examples." ICLR, 2015.

## License

Code is released under the MIT License. The GTSRB data are subject to the dataset's own terms.
