#15-1copy
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score,r2_score
from xgboost import XGBRegressor
import pickle


#1. data
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x,y, train_size=0.8, random_state=444,
    # stratify=y,
    )
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. model

path = './_save/pickle/'
model=  pickle.load(open(path + 'm20_pickle1_save.pickle','rb'))


#3. 훈련
#4. 평가 예측
result = model.score(x_test, y_test)
print("최종점수 : ", result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test,y_pred)
print("r2:", r2)



# 최종점수 :  0.7994888953484931
# r2: 0.7994888953484931

# 디폴트
# 최종점수 :  0.834303313332774
# r2: 0.834303313332774

#joblib
# 최종점수 :  0.822871654123954
# r2: 0.822871654123954
