import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random

from torchvision.datasets import FashionMNIST
from torchvision.transforms import Compose, ToTensor, Lambda
from torch.utils.data import DataLoader

############################ 랜덤고정 ############################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##################################################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :', DEVICE)

#1.data
transf = Compose([
    ToTensor(),
    Lambda(lambda x: x.view(-1))
])

path = './_data/torch/'

train_dataset = FashionMNIST(
    path,
    train=True,
    download=True,
    transform=transf
)

test_dataset = FashionMNIST(
    path,
    train=False,
    download=True,
    transform=transf
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

#2.model
class DNN(nn.Module):
    def __init__(self, num_features):
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )

        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.output_layer = nn.Linear(32, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)

        return x

model = DNN(784).to(DEVICE)

#3.compile,train
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train(model, criterion, optimizer, loader):
    model.train()

    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)

        loss = criterion(hypothesis, y_batch)

        loss.backward()

        optimizer.step()

        y_predict = torch.argmax(hypothesis, 1)

        acc = (y_predict == y_batch).float().mean()

        epoch_loss += loss.item()
        epoch_acc += acc.item()

    return epoch_loss / len(loader), epoch_acc / len(loader)


def evaluate(model, criterion, loader):
    model.eval()

    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

            hypothesis = model(x_batch)

            loss = criterion(hypothesis, y_batch)

            y_predict = torch.argmax(hypothesis, 1)

            acc = (y_predict == y_batch).float().mean()

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return epoch_loss / len(loader), epoch_acc / len(loader)


EPOCH = 10

for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)

    print(f'epoch : {epoch}, loss : {loss:.4f}, acc: {acc:.3f}, '
          f'val_loss: {val_loss:.4f}, val_acc:{val_acc:.3f}')

#4.evaluate,predict
loss, acc = evaluate(model, criterion, test_loader)

print('======================')
print('최종 loss : ', loss)
print('최종 acc : ', acc)