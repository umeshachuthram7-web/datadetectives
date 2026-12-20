# Phase 2 Proposal: Traffic Sign Recognition and Adversarial Robustness

**Submission title:** Phase 2 - Proposal and Code Implementation - [Your Name]  
**Student:** [Your Name]  
**Course:** [Course / section]  
**Date:** [Submission date]

## Abstract

This project proposes a reproducible image classification baseline for German traffic signs and an interactive front end for explaining adversarial robustness. A convolutional neural network (CNN) will classify the 43 GTSRB traffic sign categories. The study will compare clean-image performance with performance under small adversarial perturbations, using Fast Gradient Sign Method (FGSM) and Projected Gradient Descent (PGD) where compute resources permit. A browser-based teaching demo will let users explore perturbation strength and attack settings. Its current implementation is explicitly illustrative and does not claim live model inference. An initial one-epoch smoke run on 215 balanced examples completed with 8.8% training accuracy; this is only evidence that a small training path executes, not a benchmark result.

## Problem statement

Traffic sign recognition is a practical computer vision task. Neural image classifiers may be sensitive to carefully constructed input perturbations, which raises questions about reliability when images are noisy or manipulated. This project builds a baseline and a clear way to communicate the robustness problem, while keeping measured results separate from conceptual visualization.

## Aim and objectives

**Aim:** Build a reproducible traffic sign classification project and a professor-facing interactive front end that explains adversarial perturbations.

1. Prepare GTSRB image and label data for a 43-class classification task.
2. Train a compact CNN baseline and record its configuration and evaluation metrics.
3. Implement FGSM and PGD evaluation and compare clean versus perturbed accuracy when resources permit.
4. Develop a responsive interactive page that explains attack controls and clearly distinguishes illustration from inference.
5. Document dataset provenance, setup, execution, limitations, and reproducibility.

## Research questions

1. What clean test accuracy does the selected CNN achieve on GTSRB under the documented training setup?
2. How does test accuracy change as FGSM or PGD perturbation strength increases?
3. Does adversarial training improve robustness, and what trade-off does it introduce in clean accuracy?

## Proposed method

### Data

Use the German Traffic Sign Recognition Benchmark, containing 43 traffic sign classes. The dataset will be obtained through the official benchmark or the linked Kaggle copy. The repository will link to the data rather than redistribute it. Training and test splits must remain separate; any validation split will be sampled only from training data with a fixed seed.

### Baseline model

Resize images to 32 by 32 pixels, normalize RGB values, and train a small CNN with cross-entropy loss and Adam. Save the model state and configuration. Report the seed, split, epochs, batch size, device, and accuracy. The repository script provides configurable full-data and balanced-subset modes.

### Robustness study

For a completed evaluation, generate FGSM perturbations using a selected epsilon and PGD perturbations using multiple projected gradient steps. Report clean accuracy and attacked accuracy over the same held-out examples, with epsilon and PGD step count stated. Adversarial training may be added as a follow-on condition. No robustness measurements should be inferred from the current HTML demo.

### Front end

The standalone page exposes FGSM/PGD concept controls, perturbation strength, and PGD steps, with a visual noise illustration and explanatory text. It states that it does not call a model. A future integration can connect a trained model and a real image/attack API after the backend evaluation is implemented.

## Deliverables

- Organized source repository with training script, dependency list, README, and license.
- Dataset access and run instructions.
- Standalone interactive webpage.
- Kaggle notebook link for the prior exploratory run.
- Proposal document and final results/figures after the full experiment is completed.
- GitHub repository and Zenodo DOI to be added after publication.

## Evaluation plan

Primary metrics are top-1 classification accuracy on held-out clean images and attacked images. Record attack method, epsilon, PGD steps, sample count, hardware, and random seed. Include a confusion matrix and representative examples only when generated from a completed run. The current smoke result (215 training examples; 8.8% training accuracy after one epoch) is reported solely as a pipeline check.

## Work plan

| Stage | Work | Output |
|---|---|---|
| 1 | Verify data paths and establish reproducible baseline | Baseline checkpoint and clean metrics |
| 2 | Implement and evaluate FGSM and PGD | Robustness table and figures |
| 3 | Add adversarial training if compute allows | Comparative metrics |
| 4 | Improve the front end and connect real inference if supported | Interactive project demo |
| 5 | Finalize documentation and publish code/release | GitHub link and Zenodo DOI |

## Risks and limitations

The previous full CSV/image loading attempt was too slow in the available CPU session. The bounded smoke run completed, but its low accuracy and small sample count make it unsuitable as a final model. A GPU runtime, optimized data loading, and longer training are needed for defensible results. The current front end is educational only. Robustness claims require actual model-based attack evaluation on a held-out split.

## References

- Stallkamp, J., Schlipsing, M., Salmen, J., and Igel, C. “The German Traffic Sign Recognition Benchmark: A multi-class classification competition.” *2011 IEEE International Joint Conference on Neural Networks*.
- Goodfellow, I. J., Shlens, J., and Szegedy, C. “Explaining and Harnessing Adversarial Examples.” ICLR, 2015.
- Madry, A. et al. “Towards Deep Learning Models Resistant to Adversarial Attacks.” ICLR, 2018.
- Dataset: [GTSRB official benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html).
