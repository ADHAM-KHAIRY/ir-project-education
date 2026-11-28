FROM apache/spark:3.5.9-scala2.12-java17-python3-ubuntu

USER root

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# run as the host user so files written to the mounted outputs/ are not owned by root
ARG HOST_UID=1000
ARG HOST_GID=1000
RUN groupmod -o -g "${HOST_GID}" spark \
 && usermod -o -u "${HOST_UID}" -g "${HOST_GID}" -d /home/spark spark \
 && mkdir -p /home/spark /tmp/spark-work \
 && chown -R "${HOST_UID}:${HOST_GID}" /home/spark /tmp/spark-work

ENV PATH="/opt/spark/bin:${PATH}" \
    HOME=/home/spark \
    PYSPARK_PYTHON=python3 \
    PYTHONDONTWRITEBYTECODE=1 \
    SPARK_WORKER_DIR=/tmp/spark-work

USER spark
WORKDIR /workspace
