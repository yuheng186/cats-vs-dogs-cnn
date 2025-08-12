import os
from dotenv import load_dotenv
import numpy as np
import random
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Load environment variables
load_dotenv()

# Dataset file paths
base_dir = os.getenv('BASE_DIR')

if not base_dir:
    raise RuntimeError("BASE_DIR not set. Add it to your .env before running.")

train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')
test_dir = os.path.join(base_dir, 'test')

# Cat images file paths
cats_train_dir = os.path.join(train_dir, 'cats')
cats_validation_dir = os.path.join(validation_dir, 'cats')
cats_test_dir = os.path.join(test_dir, 'cats')

# Dog images file paths
dogs_train_dir = os.path.join(train_dir, 'dogs')
dogs_validation_dir = os.path.join(validation_dir, 'dogs')
dogs_test_dir = os.path.join(test_dir, 'dogs')

# Number of training, validation, and test images
print(f"Total training cat images: {len(os.listdir(cats_train_dir))}")
print(f"Total validation cat images: {len(os.listdir(cats_validation_dir))}")
print(f"Total test cat images: {len(os.listdir(cats_test_dir))}")

print(f"Total training dog images: {len(os.listdir(dogs_train_dir))}")
print(f"Total validation dog images: {len(os.listdir(dogs_validation_dir))}")
print(f"Total test dog images: {len(os.listdir(dogs_test_dir))}")

# Data augmentation parameters
batch_size = 32
datagen_args = dict(
    rotation_range=20, # Rotate images up to 20 degress
    width_shift_range=0.2, # Shift images horizontally 20% of width
    height_shift_range=0.2, # Shift images vertically 20% of height
    rescale=1./255
)

# Initialise data augmentation object
train_datagen = ImageDataGenerator(**datagen_args)

validation_test_datagen = ImageDataGenerator(rescale=1./255)

# Training data generator
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(100, 100), # Resize images to 100x100
    batch_size=batch_size,
    class_mode='binary', # Binary classification (cats vs dogs)
    interpolation='lanczos', # Use lanczos for good quality image resizing
    shuffle=True
)

# Validation data generator
validation_gen = validation_test_datagen.flow_from_directory(
    validation_dir,
    target_size=(100, 100),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)

# Test data generator
test_gen = validation_test_datagen.flow_from_directory(
    test_dir,
    target_size=(100, 100),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)

# Train data info
print("number of training images: ", train_gen.samples)
print("number of classes: ", len(train_gen.class_indices))
print("number of training images in the classes: ", train_gen.samples / len(train_gen.class_indices))

print("class indices: ", train_gen.class_indices)

def train_with_callbacks(model, train_gen, validation_gen, model_name, epochs=20):
    """
    Train model with early stopping and model checkpoint.

    Parameters:
    model: Compiled Keras model to train.
    train_gen: Training data generator.
    validation_gen: Validation data generator.
    model_name: Name of the model for saving checkpoints.
    epochs: Number of epochs to train.
    """
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5, # Stop training if val loss no improve for 5 epochs
        restore_best_weights=True # Use best weights from the training
    )

    checkpoint = ModelCheckpoint(
        filepath=f'models/{model_name}_best.keras',
        monitor='val_loss',
        save_best_only=True,
    )

    history = model.fit(
        train_gen,
        epochs=epochs,
        steps_per_epoch=len(train_gen),
        validation_data=validation_gen,
        validation_steps=len(validation_gen),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    return history

def get_prediction(model, data_generator):
    """
    Get both predicted probabilities and rounded labels from the models
    """
    pred_probs = model.predict(data_generator, steps=len(data_generator)) # Raw possibilites (e.g., [0.14], [0.69] etc)

    pred_labels = np.round(pred_probs).astype(int).flatten() 

    return pred_probs, pred_labels

def plot_confusion_matrix(y_true, y_pred, class_names=None, model_name=None, title='Confusion Matrix'):
    """
    Plot confusion matrix using matplotlib

    Parameters:
    - y_true: True labels
    - y_pred: Predicted labels
    - class_names: List of class names for the x and y ticks
    - model_name: Name of the model (optional, for title)
    - title: Title of the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))

    if model_name:
        title = f"{title} - {model_name}"

    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()

    if class_names is None:
        class_names = np.arange(cm.shape[0])  # Use indices if not provided
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # Write numbers inside the matrix
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()

def main():
    # Build CNN - method 1
    model_small = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid') # Output layer for binary classification
    ])

    # Build CNN - method 2
    """
    model_small = Sequential()

    model_small.add(Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)))
    model_small.add(MaxPooling2D(pool_size=(2, 2)))

    model_small.add(Conv2D(64, (3, 3), activation='relu'))
    model_small.add(MaxPooling2D(pool_size=(2, 2)))

    model_small.add(Flatten())

    model_small.add(Dense(64, activation='relu'))
    model_small.add(Dense(1, activation='sigmoid'))
    """

    model_small.compile(loss='binary_crossentropy', 
                optimizer='adam', 
                metrics=['accuracy'])

    # Train the model
    history_small = train_with_callbacks(model_small, train_gen, validation_gen, 'model_small')

    # Bigger CNN
    model_big = Sequential()

    model_big.add(Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)))
    model_big.add(MaxPooling2D(pool_size=(2, 2)))

    model_big.add(Conv2D(64, (3, 3), activation='relu'))
    model_big.add(MaxPooling2D(pool_size=(2, 2)))

    model_big.add(Conv2D(128, (3, 3), activation='relu'))
    model_big.add(MaxPooling2D(pool_size=(2, 2)))

    model_big.add(Flatten())

    model_big.add(Dense(128, activation='relu'))
    model_big.add(Dense(64, activation='relu'))
    model_big.add(Dense(32, activation='relu'))
    model_big.add(Dense(1, activation='sigmoid'))

    model_big.compile(loss='binary_crossentropy', 
                optimizer='adam', 
                metrics=['accuracy'])

    # Train the model
    history_big = train_with_callbacks(model_big, train_gen, validation_gen, 'model_big')

    # CNN model with no max pooling
    model_no_max = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        Conv2D(64, (3, 3), activation='relu'),

        Flatten(),

        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model_no_max.compile(loss='binary_crossentropy', 
                optimizer='adam', 
                metrics=['accuracy'])

    # Train the model
    history_no_max = train_with_callbacks(model_no_max, train_gen, validation_gen, 'model_no_max')

    # CNN with diff optimizer - SGD
    model_sgd = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model_sgd.compile(loss='binary_crossentropy', 
                optimizer='sgd', # Using SGD optimizer
                metrics=['accuracy'])

    # Train the model
    history_sgd = train_with_callbacks(model_sgd, train_gen, validation_gen, 'model_sgd')

    # CNN with diff optimizer - RMSprop
    model_rmsprop = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model_rmsprop.compile(loss='binary_crossentropy', 
                optimizer='rmsprop',
                metrics=['accuracy'])

    # Train the model
    history_rmsprop = train_with_callbacks(model_rmsprop, train_gen, validation_gen, 'model_rmsprop')

    # Prediction
    pred_probs_small, pred_labels_small = get_prediction(model_small, test_gen)

    pred_probs_big, pred_labels_big = get_prediction(model_big, test_gen)

    pred_probs_no_max, pred_labels_no_max = get_prediction(model_no_max, test_gen)

    pred_probs_sgd, pred_labels_sgd = get_prediction(model_sgd, test_gen)

    pred_probs_rmsprop, pred_labels_rmsprop = get_prediction(model_rmsprop, test_gen)

    # Plot confusion matrices for each model
    y_true = test_gen.classes 

    class_names = list(test_gen.class_indices.keys())
    print("Class names:", class_names)

    plot_confusion_matrix(y_true, pred_labels_small, class_names=class_names, 
                        model_name='Small Model', title='Confusion Matrix - Smaller Model')

    plot_confusion_matrix(y_true, pred_labels_big, class_names=class_names, 
                        model_name='Big Model', title='Confusion Matrix - Bigger Model')

    plot_confusion_matrix(y_true, pred_labels_no_max, class_names=class_names, 
                        model_name='No Max Pooling Model', title='Confusion Matrix - No Max Pooling Model')

    plot_confusion_matrix(y_true, pred_labels_sgd, class_names=class_names, 
                        model_name='SGD Model', title='Confusion Matrix - SGD Model')

    plot_confusion_matrix(y_true, pred_labels_rmsprop, class_names=class_names, 
                        model_name='RMSprop Model', title='Confusion Matrix - RMSprop Model')

    # Round predictions
    y_true = test_gen.classes 

    # Small model metrics
    print("Small Model:")
    print("Accuracy:", accuracy_score(y_true, pred_labels_small))
    print(classification_report(y_true, pred_labels_small))
    print("-" *60)

    # Big model metrics
    print("Big Model:")
    print("Accuracy:", accuracy_score(y_true, pred_labels_big))
    print(classification_report(y_true, pred_labels_big))
    print("-" *60)

    # No max pooling model metrics
    print("No Max Pooling Model:")
    print("Accuracy:", accuracy_score(y_true, pred_labels_no_max))
    print(classification_report(y_true, pred_labels_no_max))
    print("-" *60)

    # SGD model metrics
    print("SGD Model:")
    print("Accuracy:", accuracy_score(y_true, pred_labels_sgd))
    print(classification_report(y_true, pred_labels_sgd))
    print("-" *60)

    # RMSprop model metrics
    print("RMSprop Model:")
    print("Accuracy:", accuracy_score(y_true, pred_labels_rmsprop))
    print(classification_report(y_true, pred_labels_rmsprop))

if __name__ == "__main__":
    main()