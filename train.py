import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# 1. Preprocessed data aur mappings load karein
with open('models/char2idx.json', 'r') as f:
    char2idx = json.load(f)

vocab_size = len(char2idx)

# Yahan hum preprocess.py se X aur y generate kar sakte hain ya wahi logic yahan dobara likh sakte hain
with open('shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

seq_length = 100
stride = 3
input_sequences = []
target_sequences = []

for i in range(0, len(text) - seq_length, stride):
    input_seq = text[i : i + seq_length]
    target_seq = text[i + 1 : i + seq_length + 1]
    input_sequences.append([char2idx[ch] for ch in input_seq])
    target_sequences.append([char2idx[ch] for ch in target_seq])

X = np.array(input_sequences)
y = np.array(target_sequences)

# Train-Validation Split (90% - 10%)
split_idx = int(0.9 * len(X))
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]

# 2. Model Architecture (GRU cells - Option C enhancement)
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=128, input_length=seq_length),
    GRU(256, return_sequences=True, dropout=0.3),
    GRU(256, return_sequences=True, dropout=0.3),
    Dense(vocab_size, activation='softmax')
])

model.summary()

# 3. Compile Model (Optimizer with gradient clipping)
optimizer = Adam(learning_rate=0.001, clipnorm=5.0)
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

# 4. Model Checkpoint Callback
os.makedirs('models', exist_ok=True)
checkpoint = ModelCheckpoint(
    filepath='models/model_epoch_{epoch:02d}.keras',
    save_weights_only=False,
    save_freq='epoch'
)

# 5. Training Start Karein
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=128,
    callbacks=[checkpoint]
)