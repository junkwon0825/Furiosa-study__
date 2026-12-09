import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

###################################### 랜덤 고정 ###################################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##################################################################################


USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device :', DEVICE)

#1. data
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x,y,train_size=0.9, shuffle=True, random_state=337,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2.model
# model = nn.Sequential(
#     nn.Linear(4, 64),
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.ReLU(),
#     nn.Linear(32, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.ReLU(),
#     nn.Linear(16, 3),            
        
# ).to(DEVICE)

class Model(nn.Module):
    def __init__(self, input_dim, output_dim):

# def model(input_dim, output_dim):
        # super().__init__()
        super(Model, self).__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64,32)
        self.linear3 = nn.Linear(32,32)
        self.linear4 = nn.Linear(32,16)
        self.linear5 = nn.Linear(16,output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self,x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        return(x)
model = Model(4,3).to(DEVICE)
                



#3. compile,train
criterion = nn.CrossEntropyLoss()
# sparse categorical cross entropy + softmax + unsqueeze
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer,x, y):
    #model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis,y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs: {}, loss: {}'.format(epoch,loss))

#4.평가 , 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred,y)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

y_predict = model(x_test)
print(y_predict[0])

y_predict = torch.argmax(y_predict,dim=1)
print(y_predict[0])
y_predict = y_predict.cpu().numpy()
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()

acc = accuracy_score(y_test, y_predict)
print('acc : ', acc)