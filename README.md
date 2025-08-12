# Cats VS Dogs Classification via CNN

This project demonstrates the implementation of Convolutional Neural Networks (CNN) in image classification (Cats VS Dogs).

This repository includes:
- `cats_vs_dogs.ipynb` — interactive notebook for exploration, visualization and small experiments.
- `cats_vs_dogs.py` — script for full training / evaluation using data generators and callbacks.
- Code trains multiple CNN variants and saves the best model checkpoints.

## Features
- Implements multiple CNN architectures (small / big / no max-pooling)
- Compare optimizers (e.g., Adam, RMSprop, SGD)
- Data augmentation (rotation, shifts) via `ImageDataGenerator`
- EarlyStopping & ModelCheckpoint callbacks to save best weights
- Simple utilities for prediction and confusion matrix plotting

## Dataset
You can use any public Cats and Dogs dataset, such as the one from [Kaggle](https://www.kaggle.com/datasets/moazeldsokyx/dogs-vs-cats)
Place the dataset into train, validation and test subfolders. (configure path via .env file)

## Usage
You can use this for any image classification application. For example:
- Cats VS Dogs
- Rice breed classification
- Anomaly detection

## How to run

### Prerequisites
Make sure you have Python 3.8 or higher installed.

### Step 1: Clone the Repository and Navigate to the Directory
```bash
git clone https://github.com/yuheng186/cats-vs-dogs-cnn.git
cd cats-vs-dogs-cnn
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Set base directory
Create a .env file first, inside .env type your file path
```bash
nano .env
BASE_DIR=full/path/to/cats-vs-dogs-cnn
Ctrl + O, Enter, Ctrl + X to save
```

### Step 4: Directory & dataset structure
Make sure your dataset directory structure looks like this:
```bash
cats-vs-dogs-cnn/    <-- BASE_DIR
  cats_vs_dogs.py
  cats_vs_dogs.ipynb
  requirements.txt
  models/
  .env
  train/
    cats/
    dogs/
  validation/
    cats/
    dogs/
  test/
    cats/
    dogs/
```

### Step 5: Run the Demo
For cats_vs_dogs.ipynb
Open Visual Studio Code, open this folder (cats-vs-dogs-cnn)
Run the code blocks one by one.

For cats_vs_dogs.py
```bash
python cats_vs_dogs.py
```
