# Traffic Sign Recognition and Adversarial Robustness

**Phase 2: Proposal and Code Implementation**  
Student: **[Your Name]**  
Course: **[Course / section]**

This project studies image classification on the German Traffic Sign Recognition Benchmark (GTSRB) and demonstrates how small adversarial perturbations can affect a classifier. It includes a reproducible PyTorch training script and a standalone interactive teaching page.

## Project status

An initial CPU smoke run completed one epoch on a balanced subset of 215 training images (5 per each of 43 classes), with 8.8% training accuracy. This is a pipeline check, not a trained benchmark model or a meaningful performance result. The full-dataset / adversarial experiment has not yet been completed. The webpage's noise is illustrative; it does not run inference or produce model predictions.

## Contents

- `src/train.py` — train a small CNN from the GTSRB CSV data, with configurable subset size and epochs.
- `web/traffic_sign_robustness_demo.html` — standalone interactive FGSM/PGD concept visualization.
- `proposal.md` — project proposal suitable for conversion to a document.
- `requirements.txt` — Python dependencies.
- `LICENSE` — MIT license for original project code.

## Dataset

Use the [GTSRB dataset](https://benchmark.ini.rub.de/gtsrb_dataset.html) or the [Kaggle GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). Dataset files are not included in this repository. For the Kaggle download, extract or attach the dataset so the root contains `Train.csv` and an image directory named `Train/`. CSV columns should include `Path` and `ClassId`.

## Run locally

Python 3.10+ is recommended. Create a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Train on the full training CSV (may take a long time on CPU):

```bash
python src/train.py --data-root /path/to/gtsrb --epochs 10 --output outputs/model.pt
```

Run a short, balanced pipeline smoke run instead:

```bash
python src/train.py --data-root /path/to/gtsrb --epochs 1 --samples-per-class 5 --output outputs/smoke-model.pt
```

On Kaggle, set `--data-root` to the attached dataset directory, for example `/kaggle/input/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`. The demo is a static HTML file; open `web/traffic_sign_robustness_demo.html` in a browser.

## Notebook and publication links

- Kaggle notebook: https://www.kaggle.com/code/umeshachuthramvelaga/notebook7faf7ee85f/edit
- Public GitHub repository: https://github.com/umeshachuthram7-web/datadetectives
- Zenodo DOI: **[add after creating a Zenodo release]**

## Scope and limitations

The current webpage is a concept demo. It does not implement FGSM or PGD against the trained model. The project implementation currently trains a clean baseline CNN; attack generation, adversarial training, and comparative robustness measurements are planned extensions. Report results only after running the corresponding evaluation.

## License and attribution

Original source and webpage code are released under the MIT License. GTSRB data remain subject to the dataset's own terms and attribution requirements; see the linked dataset documentation.
