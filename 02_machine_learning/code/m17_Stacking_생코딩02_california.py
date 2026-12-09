# Pseudo Labeling:
# 모델 예측값을 이용해서 라벨이 없는 데이터에 임시 라벨을 붙이는 기법

# Stacking:
# 같은 데이터에 여러 모델을 학습시키고,
# 각 모델의 예측값을 새로운 feature(column)로 만들어
# 마지막 meta model이 다시 학습하는 ensemble 기법

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


#1.data
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,
    random_state=444
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


#2.model
xgb = XGBRegressor()
lg = LGBMRegressor(verbosity=-1)
rf = RandomForestRegressor(random_state=333)
cat = CatBoostRegressor(verbose=0)

models = [xgb, lg, cat, rf]

train_list = []
test_list = []


#3.compile,train
for model in models:
    model.fit(x_train, y_train)

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    train_list.append(y_train_pred)
    test_list.append(y_test_pred)

    score = r2_score(y_test, y_test_pred)

    class_name = model.__class__.__name__
    print('{0} R2 : {1:.4f}'.format(class_name, score))


# 각 모델의 예측값을 새로운 컬럼으로 구성
x_train_new = np.array(train_list).T
x_test_new = np.array(test_list).T

print("새로운 train shape :", x_train_new.shape)
print("새로운 test shape :", x_test_new.shape)


# Stacking meta model
model2 = CatBoostRegressor(verbose=0)

model2.fit(x_train_new, y_train)


#4.evaluate,predict
y_pred_new = model2.predict(x_test_new)

r2 = r2_score(y_test, y_pred_new)

print("스태킹 결과 :", r2)