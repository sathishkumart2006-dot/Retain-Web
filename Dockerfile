FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=secret,id=ca,target=/run/secrets/ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-cache-dir -r requirements.txt && useradd -m retain && mkdir /data && chown retain /data
COPY --chown=retain:retain application.py login.html index.html models.joblib study.json ./
ENV DATABASE_PATH=/data/customers.sqlite3 PORT=8000
USER retain
EXPOSE 8000
CMD ["sh","-c","exec gunicorn --workers 1 --threads 4 --bind 0.0.0.0:$PORT application:app"]
