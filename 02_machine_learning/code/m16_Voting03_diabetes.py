import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score,r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier ,BaggingRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.ensemble import VotingClassifier,VotingRegressor


#1.data
x, y = load_diabetes(return_X_y=True)

# print(x.shape)   # (442, 10)
# print(y.shape)   # (442,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,
    random_state=444
)


#2.model
xgb = XGBRegressor()
lg = LGBMRegressor()
rf = RandomForestRegressor()
cat = CatBoostRegressor()
model = VotingRegressor(
    estimators=[('XGB', xgb), ('LG', lg), ('RF', rf), ('CAT', cat)],
    # voting='hard', #디폴트
    # voting='soft', 
)

#3.compile,train
model.fit(x_train, y_train)


#4.evaluate,predict
result = model.score(x_test, y_test)
print("최종점수 :", result)

y_pred = model.predict(x_test)

r2 = r2_score(y_test, y_pred)
print("r2 :", r2)

# 최종점수 : 0.5053871471159443
# r2 : 0.5053871471159443

# 최종점수 : 0.49346212997585626
# r2 : 0.49346212997585626