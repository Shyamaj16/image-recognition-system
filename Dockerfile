FROM python:3.10-slim

# System dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p static/uploads outputs/reports model

EXPOSE 5000

ENV FLASK_DEBUG=false
ENV PORT=5000

# NOTE: the trained model (model/model.h5 + model/labels.json) must exist
# before the container is started — run `python train.py` locally first,
# or train inside the container with `docker compose run app python train.py`.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "app:app"]
