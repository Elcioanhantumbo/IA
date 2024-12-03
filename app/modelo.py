import sys
import locale
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, GlobalAveragePooling2D
import numpy as np

# Ajustar a codificação do terminal
sys.stdout.reconfigure(encoding='utf-8')

# Definir o locale
locale.setlocale(locale.LC_ALL, 'en_US.utf8')

# Diretório do dataset
dataset_dir = r'C:/Users/NHANTUMBO/IA/data/dataset'

# Gerador de Dados
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalização
    return img_array

# Dados de Treinamento
train_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

# Dados de Validação
validation_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# Verificar as classes
print(train_data.class_indices)

# Definir e compilar o modelo
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    GlobalAveragePooling2D(),  # Usar GlobalAveragePooling2D para garantir que a forma da saída seja compatível
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Treinar o modelo
history = model.fit(
    train_data,
    steps_per_epoch=train_data.samples // train_data.batch_size,
    validation_data=validation_data,
    validation_steps=validation_data.samples // validation_data.batch_size,
    epochs=10
)

# Salvar o modelo treinado
model.save('C:/Users/NHANTUMBO/IA/models/model_agua.h5')

