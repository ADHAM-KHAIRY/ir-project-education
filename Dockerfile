FROM apache/spark:3.5.9-scala2.12-java17-python3-ubuntu

USER root
RUN pip3 install --no-cache-dir numpy pandas streamlit

# give the container user the id 1000 (the usual id of the first Linux user),
# so the files it writes to outputs/ belong to you and not to root
RUN groupmod -o -g 1000 spark && usermod -o -u 1000 -d /tmp spark

ENV PATH="/opt/spark/bin:$PATH"
USER spark
WORKDIR /workspace
