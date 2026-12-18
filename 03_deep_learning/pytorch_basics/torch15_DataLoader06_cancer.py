import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

# import warnings
# warnings.filterwarnings('ignore')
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
datasets = load_breast_cancer()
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
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)


############################### torch 데이터셋 만들기 #####################################
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

#######1. x와 y를 합친다.
train_set = TensorDataset(x_train,y_train)
test_set = TensorDataset(x_test, y_test)
print(train_set)  #<torch.utils.data.dataset.TensorDataset object at 0x7a05da91ebd0>
print(type(train_set)) #<class 'torch.utils.data.dataset.TensorDataset'>
print(len(train_set))  #512
print(train_set[0])
print(train_set[0][0]) #  첫번째 데이터의 x
print(train_set[0][1]) #  첫번째 데이터의 y

print("-===========================================-")
####### 2.batch를 정의한다
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
print(train_loader) #<torch.utils.data.dataloader.DataLoader object at 0x71b4dad8ac50>
print(len(train_loader)) #6
# print(train_loader[0]) #에러
# print("-==================이터레이터블=========================-")
# #1. for문으로 확인
# for aaa in train_loader:
#     print(aaa)
#     break

# #2. next()사용
# bbb = iter(train_loader)
# #aaa = bbb.next() #파이썬 버전업후 .next()는 없어져서 안써!!
# aaa = next(bbb)
# print(aaa)


#2.model
#def model(input_dim, output_dim):

class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        # super().__init__()
        super(Model, self).__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64,32)
        self.linear3 = nn.Linear(32,32)
        self.linear4 = nn.Linear(32,16)
        self.linear5 = nn.Linear(16,output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        x = self.sigmoid(x)
        return(x)
model = Model(30,1).to(DEVICE)
                



#3. compile,train
criterion = nn.BCELoss()
# sparse categorical cross entropy + softmax + unsqueeze
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    #model.train()
    total_loss = 0

    for x_batch, y_batch in loader:

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis,y_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer,  train_loader)
    print('epochs: {}, loss: {}'.format(epoch,loss))

#4.평가 , 예측
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred,y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)


    return total_loss / len(loader), y_predict, y_test2

last_loss,y_predict,y_test2 = evaluate(model, criterion, test_loader)
print("최종 loss :", last_loss)

# print(y_predict)
# print(y_test2)

y_predict = np.round(y_predict.cpu().numpy())
y_test2 = y_test2.cpu().numpy()

acc = accuracy_score(y_test2, y_predict)
print('acc : ', acc)