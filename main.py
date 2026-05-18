import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Mengimport dataset
dataset_path = "./rockpaperscissors"

# Membuat ImageDataGenerator untuk data latih dan validasi
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Melatih model dengan data latih dan validasi
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training',
)

# Melatih model dengan data validasi
validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
)

# Membuat model Sequential dengan arsitektur CNN
model = Sequential([
    Conv2D(32, (3,3), activation= 'relu', input_shape = (150,150,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation= 'relu'),
    MaxPooling2D(2,2),  
    Conv2D(128, (3,3), activation= 'relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(512,activation= 'relu'),
    Dense(3, activation= 'softmax')
])

# Menampilkan ringkasan model
model.summary()

# Mengkompilasi model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# Menampilkan loss dan akurasi
val_loss, val_acc = model.evaluate(validation_generator)
print(f'Validation loss: {val_loss}, Validation accuracy: {val_acc}')
pd.DataFrame(history.history).plot()    # Tambahan kod buat menampilkan grafik loss dan akurasi
plt.show()

# Memprediksi data validasi
predictions = model.predict(validation_generator)
print(predictions)  # Output berupa probabilitas prediksi tiap kelas