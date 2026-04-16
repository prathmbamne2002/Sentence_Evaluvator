# Conversation Facet Evaluator

Evaluates any sentence across **300+ facets** (linguistic quality, emotion, safety, pragmatics) using **Llama 3 8B** running locally via Ollama.

---

## Project Structure

```
.
├── app.py              # Streamlit UI + batch evaluation logic
├── clean_facets.csv    # Facet list (one facet per row)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## How It Works

1. The 300 facets are split into **batches of 15**.
2. For each batch, a strict JSON-output prompt is sent to **Llama 3 8B** via Ollama.
3. The model returns a JSON array with `facet`, `score` (1–5), and `confidence_score` (0.0–1.0).
4. Results from all batches are combined and shown in an interactive table.

This batching design means you can scale to **5000+ facets** without changing any architecture – just add rows to `clean_facets.csv`.

---

## Quick Start (Docker – recommended)

```bash
# 1. Clone / copy all files into one folder
# 2. Start everything
docker compose up --build

# First run downloads the Llama 3 model (~4.7 GB) – takes a few minutes.
# Once ready, open:  http://localhost:8501
```

---

## Quick Start (Local, no Docker)

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com) installed and running

```bash
# Pull the model once
ollama pull llama3

# Install Python deps
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## UI Walkthrough

| Step | What to do |
|------|-----------|
| 1 | Type any sentence in the text box |
| 2 | Click **▶ Run Evaluation** |
| 3 | Watch the progress bar as each batch is evaluated |
| 4 | View the colour-coded results table |
| 5 | Optionally filter by minimum Score / Confidence |
| 6 | Download results as CSV |

---

## Scaling to 5000 Facets

Just add more rows to `clean_facets.csv`. The batch loop automatically handles any number of facets — no code changes needed.

---

## Configuration (top of `app.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `BATCH_SIZE` | `15` | Facets per LLM call |
| `MODEL_NAME` | `llama3` | Ollama model tag |
| `OLLAMA_URL` | `http://ollama:11434/api/generate` | Change to `http://localhost:11434/...` for local run |
