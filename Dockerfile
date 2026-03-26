FROM python:3.11-slim

WORKDIR /app

# 시스템 의존성 (PyMuPDF, pdfplumber용)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Python 의존성
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 소스 코드
COPY src/ ./src/
COPY .env.example .env.example

# 데이터 디렉토리
RUN mkdir -p data/raw data/processed qdrant_data

EXPOSE 8090

CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "8090"]
