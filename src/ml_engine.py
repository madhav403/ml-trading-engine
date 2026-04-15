from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier

class MLEngine:
    def __init__(self):
        # THE FIX: Added class_weight='balanced' to stop the AI from defaulting to "Buy"
        self.model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=5, 
            class_weight='balanced', 
            random_state=42
        )
        
        self.features = [
            'SMA_20', 'SMA_50', 'Volatility', 'Volume_Change', 
            'RSI_14', 'MACD', 'MACD_Signal'
        ]
        
    def train_and_predict(self, data):
        print("Training the Machine Learning model...")
        
        # 1. Split Data: Train on the first 80% of the timeline, Test on the most recent 20%
        split_index = int(len(data) * 0.8)
        train_data = data.iloc[:split_index]
        test_data = data.iloc[split_index:]

        # 2. Separate Inputs (X) and Target Answers (y)
        X_train = train_data[self.features]
        y_train = train_data['Target']
        X_test = test_data[self.features]
        y_test = test_data['Target']

        # 3. Train the AI on the past data
        self.model.fit(X_train, y_train)

        # 4. Make Predictions on the unseen Test data
        predictions = self.model.predict(X_test)
        
        # 5. Evaluate the model's raw accuracy
        accuracy = accuracy_score(y_test, predictions)
        print(f"Model Accuracy on Unseen Data: {accuracy * 100:.2f}%\n")
        
        # 6. Generate trading signals (1 or 0) for the entire timeline for the backtester
        data['ML_Signal'] = self.model.predict(data[self.features])
        
        return data