# PyTorch Basics

Furiosa AI Agent School에서 학습한 PyTorch 기초 및 딥러닝 실습 코드 정리.

## Learning Flow

1. CUDA / Device
2. Tensor operations
3. Standard Scaling
4. Autograd / `torch.no_grad()`
5. Deep Learning basics
6. MLP
7. Train / Test Split
8. Binary Classification
9. Regression
10. Multiclass Classification
11. Random Seed / Reproducibility
12. `TensorDataset` / `DataLoader`
13. CNN
14. Image Classification
   - MNIST
   - FashionMNIST
   - CIFAR10
   - CIFAR100

## Core Concepts

### Device

PyTorch tensor와 model을 CPU 또는 CUDA device에 배치한다.

```python
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
model = model.to(DEVICE)
```

### Training Loop

PyTorch 학습의 기본 흐름:

```text
DataLoader
→ mini-batch
→ forward
→ loss
→ zero_grad
→ backward
→ optimizer.step
```

### Classification

Binary classification:

```text
Linear(..., 1)
→ Sigmoid
→ BCELoss
```

Multiclass classification:

```text
Linear(..., num_classes)
→ CrossEntropyLoss
→ argmax
```

### Regression

Regression model은 마지막 출력에 분류용 activation을 사용하지 않고 MSE 기반으로 학습한다.

```text
Linear(..., 1)
→ MSELoss
```

### DataLoader

`TensorDataset`으로 x와 y를 묶고 `DataLoader`에서 mini-batch 단위로 학습한다.

```python
train_set = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
```

### CNN

PyTorch CNN 입력 shape:

```text
(batch, channel, height, width)
```

MNIST / FashionMNIST:

```text
(B, 1, H, W)
```

CIFAR10 / CIFAR100:

```text
(B, 3, H, W)
```

CNN 실습에서는 `Conv2d → ReLU → MaxPool2d → Flatten → Linear` 구조를 사용했다.

## Files

- `torch01_*` : GPU / CUDA basics
- `torch02_*` : Device handling
- `torch03_*`, `torch04_*` : Tensor / GPU exercises
- `torch05_*` : Standard Scaling
- `torch06_*` : Autograd / no_grad
- `torch07_*` : Deep learning basics
- `torch08_*` : MLP
- `torch09_*` : Train / Test split
- `torch10_*` : Binary classification
- `torch11_*` : Regression
- `torch12_*` : Multiclass classification
- `torch13_*` : Random seed / reproducibility
- `torch14_*` : Class-based model practice
- `torch15_cnn_mnist.py` : MNIST CNN
- `torch15_cnn_fashionmnist.py` : FashionMNIST CNN
- `torch15_cnn_cifar10.py` : CIFAR10 CNN
- `torch15_cnn_cifar100.py` : CIFAR100 CNN

## Dataset / Task Summary

| Dataset | Task | Input | Output |
|---|---|---:|---:|
| Breast Cancer | Binary Classification | 30 features | 1 |
| Santander | Binary Classification | tabular | 1 |
| Diabetes | Regression | 10 features | 1 |
| California Housing | Regression | 8 features | 1 |
| Iris | Multiclass Classification | 4 features | 3 |
| MNIST | Image Classification | 1×56×56 | 10 |
| FashionMNIST | Image Classification | 1×56×56 | 10 |
| CIFAR10 | Image Classification | 3×56×56 | 10 |
| CIFAR100 | Image Classification | 3×56×56 | 100 |

## Notes

- StandardScaler는 train data에 `fit`하고 test data에는 `transform`만 적용해 Data Leakage를 방지한다.
- `CrossEntropyLoss`는 모델의 raw logits를 입력으로 받으므로 마지막에 Softmax를 직접 추가하지 않는다.
- CNN에서는 DNN처럼 이미지를 1차원으로 먼저 펼치지 않고 spatial structure를 유지한 채 `Conv2d`를 적용한다.
- 재현성 실습을 위해 Python, NumPy, PyTorch random seed를 고정했다.
