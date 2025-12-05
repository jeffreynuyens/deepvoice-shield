import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Configuración
SAMPLE_RATE = 22050
DURATION = 3 
N_MELS = 128

# Rutas EXACTAS que acabamos de crear
RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
# Estas deben coincidir con los nombres de tus carpetas dentro de raw
CLASSES = ["ai", "human"] 

def process_dataset():
    print("iniciando conversión audio a espectrograma")
    
    for label in CLASSES:
        # Construye la ruta: data/raw/human o data/raw/ai
        raw_path = os.path.join(RAW_DIR, label)
        proc_path = os.path.join(PROC_DIR, label)
        
        # Crear carpeta de destino si no existe
        os.makedirs(proc_path, exist_ok=True)
        
        # Verificar que la carpeta de origen exista
        if not os.path.exists(raw_path):
            print(f"no existe la carpeta {raw_path}")
            continue

        files = [f for f in os.listdir(raw_path) if f.endswith(('.wav', '.mp3', '.m4a'))]
        print(f"procesando carpeta '{label}': {len(files)} archivos encontrados")
        
        for i, filename in enumerate(files):
            try:
                file_path = os.path.join(raw_path, filename)
                # Cargar y cortar/rellenar a 3 segundos
                y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
                target_len = SAMPLE_RATE * DURATION
                if len(y) < target_len:
                    y = np.pad(y, (0, target_len - len(y)), mode='constant')
                elif len(y) > target_len:
                    y = y[:target_len]
                
                # Generar Espectrograma
                S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
                S_dB = librosa.power_to_db(S, ref=np.max)
                
                # Guardar Imagen
                save_path = os.path.join(proc_path, f"{i}.png")
                plt.figure(figsize=(10, 4))
                plt.axis('off')
                librosa.display.specshow(S_dB, sr=sr)
                plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
                plt.close()
                
            except Exception as e:
                print(f"error en archivo {filename}: {e}")

    print("procesamiento terminado")

if __name__ == "__main__":
    process_dataset()