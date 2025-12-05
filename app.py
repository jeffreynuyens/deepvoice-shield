from fastapi import FastAPI, File, UploadFile
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import os
import uuid

app = FastAPI(title="DeepVoice Shield")
model = load_model("deepvoice_model.h5")

# deben coincidir con train.py
IMG_HEIGHT = 281
IMG_WIDTH = 718

def process_audio(filepath):
    y, sr = librosa.load(filepath, sr=22050, duration=3)
    target_len = 22050 * 3
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode='constant')
    elif len(y) > target_len:
        y = y[:target_len]
        
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    img_path = f"/tmp/{uuid.uuid4()}.png"
    plt.figure(figsize=(10, 4))
    plt.axis('off')
    librosa.display.specshow(S_dB, sr=sr)
    plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return img_path

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_file = f"/tmp/{file.filename}"
    with open(temp_file, "wb") as f:
        f.write(await file.read())
    
    try:
        img_path = process_audio(temp_file)
        
        # cargar imagen y predecir
        img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        
        score = float(model.predict(x)[0][0])
        # 0 = AI, 1 = Human 
        label = "Human" if score > 0.5 else "AI Deepfake"
        confidence = score if score > 0.5 else 1 - score
        
        return {"result": label, "confidence": f"{confidence:.2f}"}
    finally:
        if os.path.exists(temp_file): os.remove(temp_file)