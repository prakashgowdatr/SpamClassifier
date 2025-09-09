# Spam Detection with LSTM

This project implements a spam detection model using a Bidirectional LSTM neural network to classify SMS messages as either spam or ham (non-spam).

## Project Overview

The model processes SMS text data through several preprocessing steps and uses a deep learning architecture to achieve high accuracy in spam detection.

## Dataset

The model uses the `spam.csv` dataset from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset?resource=download) which contains:
- SMS messages (v2 column)
- Labels (v1 column: 'spam' or 'ham')

## Model Architecture

The neural network consists of:
- Embedding layer (32 dimensions)
- Bidirectional LSTM layer (64 units)
- Dense layer (16 units, ReLU activation)
- Dropout layer (10%)
- Output layer (1 unit, sigmoid activation)

## Performance

The model achieves excellent performance metrics:
- **Precision**: 99.21%
- **Recall**: 91.24%
- **F1 Score**: 95.06%

## Key Features

1. **Text Preprocessing**: Includes hyperlink removal, lowercasing, number removal, punctuation removal, whitespace cleaning, and newline replacement
2. **Tokenization**: Converts text to sequences using Keras Tokenizer
3. **Sequence Padding**: Ensures uniform input length (max_len=2000)
4. **Label Encoding**: Converts categorical labels to numerical values

## Requirements

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
