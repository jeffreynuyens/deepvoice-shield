FROM python:3.10-slim

WORKDIR /app

# Instalar dependencias de sistema críticas
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar todo el código y el modelo
COPY app.py .
COPY process_audio.py .
COPY deepvoice_model.h5 .

# Crear carpeta temporal
RUN mkdir -p /tmp

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]