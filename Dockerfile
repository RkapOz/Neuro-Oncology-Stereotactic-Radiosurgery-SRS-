FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PORT=8080

WORKDIR /app

# Dependensi runtime minimal untuk OpenMP (XGBoost/SciPy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Instalasi dependensi Python terlebih dahulu untuk memanfaatkan cache layer Docker
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Salin kode sumber aplikasi
COPY . .

# Pra-latih model XGBoost saat build image agar startup kontainer Cloud Run instan
RUN mkdir -p artifacts && \
    python -c "from core.ml_trainer import train_and_evaluate_pipeline; train_and_evaluate_pipeline(n_samples=3000, seed=42, save_artifact=True)"

# Jalankan kontainer sebagai user non-root demi keamanan produksi
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
