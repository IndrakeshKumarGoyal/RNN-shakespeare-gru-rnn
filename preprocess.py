import os
import urllib.request

# Automatically download Shakespeare dataset if not present
file_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
file_name = "shakespeare.txt"

if not os.path.exists(file_name):
    print("Downloading Shakespeare dataset...")
    urllib.request.urlretrieve(file_url, file_name)
    print("Download complete!")
else:
    print("shakespeare.txt already exists.")


import os
import json
import numpy as np

# 1. Text Load Karein (Shakespeare text file ka path dein)
# Agar file nahi hai, toh Shakespeare corpus ka raw text download karke 'shakespeare.txt' naam se rakh lein.
with open('shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Total characters: {len(text)}")

# 2. Vocabulary aur Mappings Banayein
vocab = sorted(list(set(text)))
vocab_size = len(vocab)
print(f"Vocabulary size: {vocab_size}")

char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}

# Mappings ko 'models/' folder mein save kar dein
os.makedirs('models', exist_ok=True)
with open('models/char2idx.json', 'w') as f:
    json.dump(char2idx, f)
with open('models/idx2char.json', 'w') as f:
    json.dump(idx2char, f)

# 3. Sliding Window se Sequences Banayein (Sequence Length = 100, Stride = 3)[span_3](start_span)[span_3](end_span)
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

# 4. Train-Validation Split (90% Train, 10% Validation)[span_4](start_span)[span_4](end_span)
split_idx = int(0.9 * len(X))
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]

print(f"X_train shape: {X_train.shape}, X_val shape: {X_val.shape}")