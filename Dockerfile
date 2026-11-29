FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trader trader
COPY config.example.toml .
# a config.toml-t és az adatbázist kötetként érdemes csatolni: -v $PWD/data:/data
CMD ["python", "-m", "trader", "-c", "/data/config.toml", "run"]
