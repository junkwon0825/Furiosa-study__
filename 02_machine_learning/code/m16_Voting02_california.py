import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score,r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier ,BaggingRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.ensemble import VotingClassifier,VotingRegressor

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
xgb = XGBRegressor()
lg = LGBMRegressor()
rf = RandomForestRegressor()
cat = CatBoostRegressor()
model = VotingRegressor(
    estimators=[('XGB', xgb), ('LG', lg), ('RF', rf), ('CAT', cat)],
    # voting='hard', #디폴트
    # voting='soft', 
)

#3. 훈련
model.fit(x_train, y_train)
#4. 평가 예측
result = model.score(x_test, y_test)
print("최종점수 : ", result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test,y_pred)
print("r2:", r2)


# 배깅에 bootstrap True
# 최종점수 :  0.7730051619658873
# r2: 0.7730051619658873


# 배깅에 bootstrap False
# 최종점수 :  0.778049689012927
# r2: 0.778049689012927

# 최종점수 :  0.7994888953484931
# r2: 0.7994888953484931