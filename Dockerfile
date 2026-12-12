# Scoring API image: docker build -t taxguard-xai . && docker run -p 8000:8000 -v $PWD/artifacts:/models taxguard-xai
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --upgrade pip && pip install '.[api]' && useradd --create-home --uid 10001 taxguard
USER taxguard
EXPOSE 8000
ENTRYPOINT ["form990-xai"]
CMD ["serve", "--model", "/models/risk_model.joblib", "--host", "0.0.0.0", "--port", "8000"]
