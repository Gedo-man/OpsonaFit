FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir .

COPY . /app

ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "raqa.main:app", "--host", "0.0.0.0", "--port", "7860"]