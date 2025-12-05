from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
from datetime import timedelta

default_args = {
    'owner': 'deepvoice_team',
    'depends_on_past': False,
    'email': ['admin@deepvoice.com'],
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# definición del pipeline
with DAG(
    'deepvoice_retraining_pipeline',
    default_args=default_args,
    description='Pipeline automático de MLOps para DeepVoice Shield',
    schedule_interval=timedelta(days=7), # Se ejecuta cada semana
    start_date=days_ago(1),
    tags=['mlops', 'security', 'tensorflow'],
) as dag:

    # tarea 1: ingesta y procesamiento 
    process_data = BashOperator(
        task_id='feature_engineering',
        bash_command='python /app/process_audio.py',
        doc_md='Convierte nuevos audios WAV raw en Mel-Spectrograms.'
    )

    # tarea 2: re-entrenamiento del modelo
    train_model = BashOperator(
        task_id='model_training',
        bash_command='python /app/train.py',
        doc_md='Entrena la CNN con los nuevos espectrogramas y registra en MLflow.'
    )

    # tarea 3: versionamiento Automático 
    version_artifacts = BashOperator(
        task_id='version_control',
        bash_command="""
            dvc add data/processed deepvoice_model.h5
            dvc push
            git add data/processed.dvc deepvoice_model.h5.dvc
            git commit -m "Auto-update: Modelo re-entrenado por Airflow"
        """
    )

    # Definir la secuencia (La flecha indica el orden)
    process_data >> train_model >> version_artifacts