"""Airflow DAG definition for scheduled daily training and API model reload.

Defines the ``nova_training`` DAG, which runs every day at 23:59 UTC and chains four tasks:
``preprocessing >> feature_engineering >> training >> reload_model``. The first three tasks run
``src/main_training.py`` inside the ``nova:latest`` Docker image. The final task calls the API's
``/reload`` endpoint so the serving process hot-loads the newly trained model without downtime.

Dependencies:
    - Airflow with the Docker and standard providers (``DockerOperator``, ``BashOperator``).
    - The ``nova:latest`` image and the ``infra_default`` Docker network (see ``infra/docker-compose.yaml``).
    - ``curl`` available in the Airflow worker, used by the reload task.

Maintainer notes:
    - The API base URL is read from the ``NOVA_API_URL`` environment variable at parse time
      (default ``http://app:5001``); a trailing slash is stripped.
    - ``catchup=False`` prevents backfilling runs between ``start_date`` and the first scheduled run.
    - Task data is shared through a mounted local ``data`` directory; production setups should use
      object storage instead.
"""

from datetime import datetime, timedelta, timezone
import os

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.providers.standard.operators.bash import BashOperator
from docker.types import Mount

NOVA_API_URL = os.getenv("NOVA_API_URL", "http://app:5001").rstrip("/")

default_args = {
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

dag = DAG(
    "nova_training",
    default_args=default_args,
    schedule="59 23 * * *",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
)


preprocessing_task = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python src/main_training.py --preprocess",
    image="nova:latest",
    network_mode="infra_default",
    task_id="preprocessing",
    mounts=[
        Mount(
            source="data", target="/nova/data"
        )  # note: Normally we do not do this via local files. I would use a cloud storage system like AWS S3 or Azure Blob Storage.
    ],
    dag=dag,
)

feat_eng_task = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python src/main_training.py --feat-eng",
    image="nova:latest",
    network_mode="infra_default",  # note: In order services to communicate each other, we add them to the same network. You do not see in docker-compose.yaml, b/c by default it puts all the services under one network called "infra_default".
    task_id="feature_engineering",
    mounts=[Mount(source="data", target="/nova/data")],
    dag=dag,
)

model_training_task = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python src/main_training.py --training",
    image="nova:latest",
    network_mode="infra_default",
    task_id="training",
    mounts=[Mount(source="data", target="/nova/data")],
    dag=dag,
)

reload_model_task = BashOperator(
    task_id="reload_model",
    bash_command=f"curl -fsS --connect-timeout 5 --max-time 60 -X POST {NOVA_API_URL}/reload",
    dag=dag,
)


(preprocessing_task >> feat_eng_task >> model_training_task >> reload_model_task)
