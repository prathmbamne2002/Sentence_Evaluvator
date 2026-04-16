# ── Stage: runtime ────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Keep Python output unbuffered so logs appear in docker logs immediately
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app source and the facet dataset
COPY app.py          .
COPY clean_facets.csv .

# Streamlit listens on 8501 by default
EXPOSE 8501

# Disable Streamlit's usage telemetry and browser auto-open
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_SERVER_HEADLESS=true

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
