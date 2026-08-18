import pandas as pd
import numpy as np
import pickle
import os

try:
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
except ImportError:
    import sys
    print("Error: Could not import required libraries. Please ensure tensorflow and scikit-learn are installed.")
    print("Run: pip install tensorflow scikit-learn pandas numpy")
    sys.exit(1)

def create_sequences(X, y, time_steps=10):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        # Only create a sequence if all frames have the same label
        if len(set(y.iloc[i:(i + time_steps)])) == 1:
            Xs.append(X.iloc[i:(i + time_steps)].values)
            ys.append(y.iloc[i])
    return np.array(Xs), np.array(ys)

def train_lstm(time_steps=10):
    print("-" * 50)
    print("POSTURE CLASSIFIER TRAINING - LSTM")
    print("-" * 50)
    print("Loading data...")
    try:
        df = pd.read_csv("posture_dataset.csv")
    except FileNotFoundError:
        print("Error: posture_dataset.csv not found. Please run collect_data.py first.")
        return

    print("Dataset composition:")
    print(df['class'].value_counts())
    print()

    # Encode labels
    label_encoder = LabelEncoder()
    df['class_encoded'] = label_encoder.fit_transform(df['class'])
    
    # Save the label encoder
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    X_data = df.drop(["class", "class_encoded"], axis=1)
    y_data = df["class_encoded"]
    
    print(f"Creating sequences of {time_steps} frames...")
    X, y = create_sequences(X_data, y_data, time_steps)
    
    if len(X) == 0:
        print("Error: Not enough sequential data to create sequences. Make sure you collect contiguous frames.")
        return
        
    print(f"Sequence data shape: X={X.shape}, y={y.shape}")
    num_classes = len(label_encoder.classes_)
    
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build Model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training LSTM model (this might take some time)...")
    # Reduced epochs for early testing, user can adjust
    history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))
    
    print("\nEvaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"LSTM Test Accuracy: {accuracy * 100:.2f}%")
    
    print("Saving model to posture_lstm_model.h5...")
    model.save("posture_lstm_model.keras") # keras is the new recommended format but we use .h5 or .keras
    
    print("\nTraining complete! You can now run predict.py with --model lstm")

if __name__ == "__main__":
    # Disable TF warnings for cleaner output
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    train_lstm(time_steps=10)
