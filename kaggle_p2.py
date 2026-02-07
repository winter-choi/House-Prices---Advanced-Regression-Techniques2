import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 데이터 불러오기
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 데이터 전처리 (예측에 영향이 큰 숫자형 변수들 위주로 선택)
features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']

# 학습 데이터 준비 
X_train = train[features]
y_train = train['SalePrice']

# 테스트 데이터 준비
X_test = test[features]

# 결측치(Nan) 처리
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# 모델 생성 및 학습
model = LinearRegression()
model.fit(X_train, y_train)

# 모델 평가 (학습 데이터 내에서의 오차 확인)
train_predictions = model.predict(X_train)
# RMSE: Root Mean Squared Error 계산 : 오차의 평균에 루트를 씌운 값
rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
print(f"학습 데이터의 RMSE: {rmse:,.2f}")

# 실제 데이터 예측
final_predictions = model.predict(X_test)

# 캐클 제출용 파일 만들기
submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': final_predictions
    })
submission.to_csv('my_submission.csv', index=False)
print("예측 완료! my_submission.csv 파일이 생성되었습니다.")

import os
print("파일 저장 위치:", os.path.abspath("my_submission.csv"))