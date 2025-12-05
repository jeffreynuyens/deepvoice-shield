import tensorflow as tf
from tensorflow.keras import layers, models
import mlflow
import mlflow.tensorflow

# Dimensiones estándar de Matplotlib (10x4 pulgadas a dpi default)
IMG_HEIGHT = 281
IMG_WIDTH = 718
BATCH_SIZE = 2 # Bajo porque tienes pocos audios al inicio
DATA_DIR = "data/processed"

def train_model():
    mlflow.set_experiment("DeepVoice_Shield_Training")
    
    with mlflow.start_run():
        print("cargando dataset...")
        # Keras infiere las etiquetas 'ai' (0) y 'human' (1) por las carpetas
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            DATA_DIR,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            label_mode='binary' 
        )
        
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            DATA_DIR,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            label_mode='binary'
        )

        model = models.Sequential([
            layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
            layers.Conv2D(16, 3, activation='relu'),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])

        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        print("entrenando")
        model.fit(train_ds, validation_data=val_ds, epochs=10)
        
        print("guardando modelo")
        model.save("deepvoice_model.h5")

if __name__ == "__main__":
    train_model()