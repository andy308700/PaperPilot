FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY app ./app
RUN useradd --create-home --uid 10001 pilot && mkdir /data && chown pilot:pilot /data
USER pilot
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
