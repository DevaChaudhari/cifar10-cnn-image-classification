# CIFAR-10 Image Classification with CNNs (PyTorch)

Hands-on project in which I designed, trained, evaluated and step-by-step improved convolutional neural networks on a **5-class, imbalanced version of CIFAR-10**.

| New label | Original CIFAR-10 classes |
|---|---|
| 0 | automobile, truck |
| 1 | frog |
| 2 | dog |
| 3 | horse, bird, deer |
| 4 | cat |

Airplane and ship are dropped. From the 50,000 training images, 15,000 / 5,000 / 5,000 are used for train / validation / test (`random_split`, seed 42).

## Architecture

![CIFAR-10 Image Classification with CNNs architecture](docs/architecture.png)

A 5-class, imbalanced CIFAR-10 task: train, diagnose and improve convolutional networks in PyTorch.

## Skills practised

- **Data preparation:** `torchvision.datasets`, class regrouping with a label map, reproducible `random_split`
- **CNN design in PyTorch:** `nn.Sequential` conv → ReLU → pooling blocks, fully connected heads, `torchinfo` summaries
- **Training workflow:** a reusable `ModelBuilder` training class (train/validation loops, loss and accuracy tracking, checkpointing)
- **Optimisation:** comparing SGD with Adam and testing different learning rates
- **Evaluation:** loss/accuracy curves, raw and normalised confusion matrices, per-class recall, spotting overfitting
- **Class imbalance:** batch class-frequency analysis, `WeightedRandomSampler`
- **Regularisation and tuning:** input normalisation (training-set statistics only), dropout, max vs average pooling

## Results

| Model | Epochs | Validation acc. | Test acc. |
|---|---|---|---|
| m2 (2 conv blocks, Adam lr 5e-4) | 12 | 0.752 | 0.744 |
| m3 (3 conv blocks, Adam lr 5e-4) | 15 | 0.760 | 0.753 |
| m2 + normalisation | 12 | 0.762 | – |
| + weighted sampler | 12 | 0.750 | – |
| **+ dropout 0.5 (final model)** | 30 | **0.773** | **0.755** |
| final model with average pooling | 30 | 0.748 | – |

**Key takeaways**
- Adam (lr 5e-4) converged far faster than SGD (lr 0.01).
- A third conv block gave a smaller model (356k vs 544k parameters) with more balanced per-class accuracy.
- The weighted sampler traded a little overall accuracy for much better recall on the minority classes.
- Dropout removed the overfitting and allowed longer training, which gave the best model.
- Max pooling beat average pooling for this task.
- Cat and dog remain the hardest classes to tell apart.

## Project structure

```
├── cifar10_cnn_classification.ipynb   # full workflow with outputs and analysis
├── src/
│   ├── ModelBuilder.py                # training/validation loop, plotting, checkpoints
│   ├── models.py                      # build_m2() / build_m3() architectures
│   ├── helpers.py                     # dataset utilities, evaluation and plotting helpers
│   └── weighted_sampler.py            # WeightedRandomSampler for class imbalance
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook cifar10_cnn_classification.ipynb
```

CIFAR-10 downloads automatically into `./datasets` on the first run. A GPU is recommended but not required.

## References

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10).
- Godoy, D. V. *Deep Learning with PyTorch Step-by-Step*. The `ModelBuilder` training class follows the structure of the book's training class.
