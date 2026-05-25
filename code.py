# Load Dataset
data = pd.read_csv("data/dataset.csv")

# Features and Target
X = data[['feature1', 'feature2']]
y = data['target']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print(predictions)
