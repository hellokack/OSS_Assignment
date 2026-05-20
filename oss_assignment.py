from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. 데이터셋 로드
wine_data = load_wine()
X = wine_data.data
y = wine_data.target

# 2. train/test split (80:20 비율)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 머신러닝 모델 학습 (랜덤 포레스트)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 4. 예측 및 정확도 출력
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("="*40)
print("사용 데이터셋: Wine (와인 분류) 데이터셋")
print("사용 알고리즘: Random Forest")
print(f"테스트 데이터 예측 정확도: {accuracy * 100:.2f}%")
print("="*40)