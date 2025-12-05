# DeepVoice Shield

# Manaury Josef Alexander Calderón y Calderón - 25000555
# Jeffrey André Nuyens Schippers - 25001216
# Julio Pablo Villatoro Alquijay - 25008493


> **Sistema de defensa de ciberseguridad para la detección de deepfakes de voz mediante deep learning.**

## Descripción del Proyecto

**DeepVoice Shield** es una solución innovadora de ciberseguridad diseñada para combatir el aumento del *Vishing* (Phishing de voz) y el fraude por suplantación de identidad. Analiza el audio convirtiéndolo en **Mel-Spectrograms** (imágenes visuales de frecuencias) y utiliza una **Red Neuronal Convolucional (CNN)** para detectar "artefactos" digitales imperceptibles al oído humano que delatan si una voz fue generada por IA (ElevenLabs, VALL-E, ChatGPT) o es humana.

### Características Principales
* **Análisis Biométrico:** Conversión de audio a imagen para detección de patrones sintéticos.
* **Portabilidad Total:** Empaquetado en Docker para funcionar en cualquier servidor Linux/Mac/Windows.
* **API REST:** Interfaz rápida con FastAPI para integración con centrales telefónicas o apps.
* **Arquitectura MLOps:** Ciclo de vida gestionado con DVC (Datos), MLflow (Métricas) y Airflow (Orquestación).

---

## Estructura del Repositorio

```text
deepvoice-shield/
├── app.py                 # API de producción 
├── process_audio.py       # Pipeline de ETL (Audio a Espectrogramas)
├── train.py               # Script de entrenamiento de la CNN
├── deepvoice_model.h5     # Modelo entrenado (Binario)
├── requirements.txt       # Dependencias del proyecto
├── Dockerfile             # Configuración para contenedor
├── README.md              # Documentación
├── dags/
│   └── deepvoice_pipeline.py  # DAG de Apache Airflow para automatización
└── data/
    ├── raw/               # Audios originales (.mp3)
    │   ├── human/         # Dataset de voces reales
    │   └── ai/            # Dataset de voces sintéticas
    └── processed/         # Imágenes generadas (Espectrogramas)
```
## Instalación

**Prerrequisitos**: Python 3.9 o 3.10 instalado.

1. Crear entorno virtual:
```bash
   python3 -m venv venv
   source venv/bin/activate  
```

2. Instalar dependencias: Se requiere libsndfile en el sistema para procesar audio.
```bash
   pip install -r requirements.txt 
```

3. Ejecutar pipeline de datos: Con los .mp3 actuales o nuevos audios. 
```bash
   python process_audio.py
```

4. Entrenar modelo: 
```bash
   python train.py
```

5. Construir la imagen de Docker:
```bash
   docker build -t deepvoice-shield .
```

6. Ejecutar el contenedor:
```bash
   docker run -p 8000:8000 deepvoice-shield
```

7. Probar: Abrir en el navegador http://localhost:8000/docs para ver la interfaz de la API.

## Uso de la API

- Endpoint: /analyze (o /predict)
- Método: POST
- Sube un archivo de audio para recibir un veredicto de autenticidad.
- Formatos soportados: .mp3.