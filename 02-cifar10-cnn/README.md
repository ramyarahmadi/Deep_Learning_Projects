# CIFAR-10 Image Classification with CNNs

Four convolutional neural networks of increasing sophistication, trained on CIFAR-10 with Keras and compared side by side. Each model changes **one main idea** compared with the previous one, so the effect of every design decision can be measured.

**Result in one line:** test accuracy grows from **59.7 %** (one convolution) to **78.2 %** (Batch Normalization + Dropout), and the best model also has the smallest overfitting gap.

## Why I did this project

I wanted to understand *why* a CNN is built the way it is, and not only how to write it. CIFAR-10 is a good test for that: the images are small, coloured and cluttered, and a few classes look alike (cat and dog, automobile and truck), so a weak design is exposed quickly. By building the models one step at a time, I can see what each layer type really adds.

## Dataset

CIFAR-10 has 60,000 colour images of size 32 x 32 in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. There are 50,000 training images and 10,000 test images. 10 % of the training images are held out as a validation set.

## The four models

| Model | Architecture | What changes | Parameters |
|---|---|---|---|
| A | 1 conv -> Flatten -> Dense | Baseline | 328,586 |
| B | 2 blocks of (1 conv + max pooling) -> Dense | Feature hierarchy and pooling | 60,362 |
| C | 2 blocks of (2 convs + max pooling) -> Dense | Depth inside each block | 106,538 |
| D | Conv -> BatchNorm -> ReLU stacks, pooling, Dropout, 3 Dense layers | Modern training recipe | 609,034 |

## Why each decision was made

**A -> B: convolution blocks and max pooling.**
One 3 x 3 convolution only sees tiny neighbourhoods. Stacking blocks builds a hierarchy: edges and colours first, then corners and curves, then object parts. Max pooling halves the height and width, so later layers see a larger part of the image, and it cuts the values entering the dense layer from 32,768 to 4,096. The result is a model with about 5.4 times fewer parameters than A, but a much better feature extractor. The filters grow from 32 to 64 because the maps get smaller while the number of patterns to describe grows.

**B -> C: two convolutions per block.**
Two stacked 3 x 3 convolutions see a 5 x 5 area, like one 5 x 5 convolution, but with 18 instead of 25 weights per channel pair. They also add one more ReLU before every pooling step, so the block can represent more complex functions. `padding='same'` keeps the size constant inside a block, so only the pooling layers shrink the maps.

**C -> D: Batch Normalization, Dropout and a richer head.**
- *Conv -> BatchNorm -> ReLU:* normalizing the output of every convolution keeps the inputs of each layer in a stable range. This makes training faster and more stable and acts as a mild regularizer. It is placed before the activation, so ReLU receives well-centred values.
- *A deeper first block (three convolutions):* the first block works at the highest resolution, where low-level features are extracted.
- *Dense(128) and Dense(64) with Dropout(0.2):* the hidden layers combine the extracted features before the final decision. Dropout randomly switches off 20 % of the inputs during training, so the dense layers cannot depend on a few neurons.

## Training setup

| Setting | Models A, B, C | Model D |
|---|---|---|
| Optimizer | `adam` | `adam` |
| Loss | `categorical_crossentropy` | `categorical_crossentropy` |
| Batch size / epochs | 64 / 10 | 64 / 10 |
| Validation split | 10 % | 10 % |
| Preprocessing | Pixels scaled to [0, 1], labels one-hot encoded | same |
| Extra | none | `BatchNormalization(momentum=0.9)` and `ReduceLROnPlateau` |

Models A to C use identical settings, so they differ only in their architecture. Model D has two extra training details (see "Fixing Model D" below). This means the C -> D comparison measures the whole *modern recipe*, and not Batch Normalization and Dropout alone.

## Results

Every model was trained once, for 10 epochs.

| Model | Parameters | Best val. accuracy | Train - val. gap | Test accuracy |
|---|---|---|---|---|
| A: 1 conv | 328,586 | 0.6216 | 0.1664 | 0.5966 |
| B: conv blocks | 60,362 | 0.7118 | 0.0591 | 0.7046 |
| C: double conv blocks | 106,538 | 0.7472 | 0.1345 | 0.7098 |
| D: BatchNorm + Dropout | 609,034 | 0.7944 | 0.0331 | **0.7821** |

*Best val. accuracy* is the best epoch. *Train - val. gap* and *test accuracy* use the final weights, so the best validation accuracy can be higher than the test accuracy.

![Validation accuracy and validation loss of the four models](results.png)

### What the results show

- **A -> B (+10.8 points of test accuracy, 5.4 times fewer parameters).** The biggest single improvement. Model A has the most parameters of the first three models, yet it is the worst: its validation loss starts to rise after epoch 7 while the training accuracy keeps growing (78 % train against 62 % validation). More parameters do not mean a better model; the right structure does.
- **B -> C (+0.5 points of test accuracy).** Model C learns faster and reaches a higher best validation accuracy (0.7472), but its validation loss is lowest around epoch 4 and then rises to almost 1.0, while the training accuracy reaches 86 %. The extra depth gave more capacity, and without regularization the model started to memorize the training set. Its gap (0.1345) is more than twice that of B.
- **C -> D (+7.2 points of test accuracy, gap from 0.1345 to 0.0331).** Model D has the highest accuracy, the lowest validation loss (0.594) and the smallest gap, even though it has the most parameters. Its validation loss goes down until the end instead of rising, which means Batch Normalization and Dropout turned the extra capacity into real learning instead of memorization.
- **Training accuracy is not the goal.** Model C has a higher final training accuracy than D (86 % against 83 %), but a worse test accuracy.

### Fixing Model D

In my first run, Model D had the same architecture but a plain `adam` optimizer with a constant learning rate and default Batch Normalization settings. Its validation curve jumped up and down (validation accuracy between 0.71 and 0.79), and the test accuracy was 0.7454 with a gap of 0.1209. There were two causes:

1. **Batch Normalization statistics lag behind.** During validation, Batch Normalization uses a running average of the training statistics. With the default `momentum=0.99` this average reacts slowly while the weights change quickly. Using `momentum=0.9` lets it follow the weights faster.
2. **The learning rate was too large at the end of training.** `ReduceLROnPlateau` halves the learning rate when the validation loss stops improving. In the final run it triggered after epoch 8, and the validation accuracy rose from 0.74 to 0.79 in the next epoch.

With these two changes, the test accuracy of Model D improved from 0.7454 to 0.7821.

### Limits of this comparison

- Each model was trained once with one random seed. Differences of about one point can change between runs, so only the large effects above should be trusted.
- The test set was used only for the final evaluation.
- Model D still improves slowly at epoch 10, so it is not fully trained.

## What I learned

- Pooling and convolution blocks reduce the model size and improve the features at the same time.
- A bigger model overfits unless something controls it. Batch Normalization, Dropout and a learning-rate schedule did that for Model D.
- Judge a model by its validation behaviour (accuracy and loss curves and the train - validation gap), and not by training accuracy alone.
- A noisy validation curve is a signal to look at the training setup (learning rate, normalization statistics) before changing the architecture.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook cifar10_cnn_4-way.ipynb
```

Every model lives in its own independent cells (build, compile, fit, evaluate), so a model can be re-run without touching the others. A GPU (for example on Google Colab) makes training much faster. The results above were produced on a Colab T4 GPU.

## Files

- `cifar10_cnn_4-way.ipynb`: the full project with explanations next to the code and the saved results
- `results.png`: validation accuracy and loss of the four models
- `requirements.txt`: the libraries to install

## Next steps

- Data augmentation (random flips, shifts, small rotations).
- Early stopping and more epochs for Model D.
- A third block with 128 filters, or `GlobalAveragePooling2D` instead of `Flatten`.
- L2 regularization on the dense layers.
- Repeat each model with several random seeds to measure the run-to-run noise.
