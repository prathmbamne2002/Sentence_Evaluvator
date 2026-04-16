"""
Conversation Facet Evaluator
- Loads facets from clean_facets.csv
- Sends user sentence to Llama 3 8B in batches of 15 facets
- Displays scores + confidence in a results table
"""

import json
import re
import time

import pandas as pd
import requests
import streamlit as st

# ── Config ──────────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://ollama:11434/api/generate"   # docker-compose service name
#OLLAMA_URL  ="http://localhost:11434/api/generate"
MODEL_NAME   = "llama3"                              # ollama model tag
BATCH_SIZE   = 15                                    # facets per LLM call
CSV_PATH     = "clean_facets.csv"

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_facets(path: str) -> list[str]:
    """Load facet names from CSV. Works with 'Cleaned_Facet' or 'Facet_Name' columns."""
    df = pd.read_csv(path)
    col = df.columns[0]          # just take the first column, whatever it's called
    return df[col].dropna().str.strip().tolist()


def make_prompt(sentence: str, facets: list[str]) -> str:
    """
    Build a strict JSON-output prompt for a single batch.
    The model must return ONLY a JSON array – nothing else.
    """
    facet_list = "\n".join(f"- {f}" for f in facets)
    return f"""You are a precise conversation-quality evaluator.

Evaluate the following sentence on EACH facet listed below.

SENTENCE:
\"{sentence}\"

FACETS TO EVALUATE:
{facet_list}

RULES:
1. Return ONLY a valid JSON array – no extra text, no markdown fences.
2. Each element must have exactly these three keys:
   - "facet"            : the facet name (string)
   - "score"            : integer from 1 (very low) to 5 (very high)
   - "confidence_score" : float from 0.0 (uncertain) to 1.0 (certain)
3. If a facet is not clearly observable in the sentence, use score=3 and confidence_score=0.3.

OUTPUT FORMAT EXAMPLE:
[
  {{"facet": "Honesty", "score": 4, "confidence_score": 0.85}},
  {{"facet": "Clarity",  "score": 2, "confidence_score": 0.70}}
]

Now output the JSON array for the {len(facets)} facets above:"""


def call_ollama(prompt: str, retries: int = 3) -> str:
    """POST to Ollama and return the raw text response."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}   # low temp → more consistent JSON
    }
    for attempt in range(retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Ollama call failed after {retries} attempts: {e}")
            time.sleep(2)
    return ""


def parse_response(raw: str, expected_facets: list[str]) -> list[dict]:
    """
    Extract the JSON array from the model's response.
    Falls back to placeholder rows if parsing fails.
    """
    # Strip any accidental markdown fences the model may add
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()

    # Find the first '[' and last ']' in case there's leading text
    start = cleaned.find("[")
    end   = cleaned.rfind("]")
    if start != -1 and end != -1:
        cleaned = cleaned[start:end+1]

    try:
        data = json.loads(cleaned)
        # Validate minimal structure
        results = []
        for item in data:
            results.append({
                "Facet":            str(item.get("facet", "?")),
                "Score":            int(item.get("score", 3)),
                "Confidence":       round(float(item.get("confidence_score", 0.5)), 2),
            })
        return results
    except (json.JSONDecodeError, ValueError):
        # Parsing failed – return neutral placeholders so the run doesn't crash
        return [
            {"Facet": f, "Score": 3, "Confidence": 0.0}
            for f in expected_facets
        ]


def evaluate_sentence(sentence: str, facets: list[str]) -> pd.DataFrame:
    """
    Core engine: chunk facets → call LLM → parse → return DataFrame.
    Uses st.progress for live UI updates.
    """
    all_results = []
    total_batches = (len(facets) + BATCH_SIZE - 1) // BATCH_SIZE

    progress_bar = st.progress(0, text="Starting evaluation…")
    status_text  = st.empty()

    for batch_idx in range(total_batches):
        start_i = batch_idx * BATCH_SIZE
        end_i   = start_i + BATCH_SIZE
        batch   = facets[start_i:end_i]

        status_text.text(
            f"Batch {batch_idx + 1}/{total_batches}  "
            f"(facets {start_i + 1}–{min(end_i, len(facets))} of {len(facets)})"
        )

        prompt  = make_prompt(sentence, batch)
        raw     = call_ollama(prompt)
        results = parse_response(raw, batch)
        all_results.extend(results)

        progress_bar.progress(
            (batch_idx + 1) / total_batches,
            text=f"Completed {batch_idx + 1}/{total_batches} batches"
        )

    status_text.empty()
    progress_bar.empty()

    return pd.DataFrame(all_results)


# ── Streamlit UI ─────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Conversation Facet Evaluator",
        page_icon="🧪",
        layout="wide"
    )

    st.title("🧪 Conversation Facet Evaluator")
    st.caption(
        "Evaluates a sentence across all facets using **Llama 3 8B** "
        f"in batches of {BATCH_SIZE}. Scores: 1 (low) → 5 (high)."
    )
    st.divider()

    # Load facets once and cache
    @st.cache_data
    def get_facets():
        return load_facets(CSV_PATH)

    facets = get_facets()
    st.sidebar.header("ℹ️ Info")
    st.sidebar.metric("Total Facets", len(facets))
    st.sidebar.metric("Batch Size",   BATCH_SIZE)
    st.sidebar.metric("Total Batches", (len(facets) + BATCH_SIZE - 1) // BATCH_SIZE)
    st.sidebar.caption(f"Model: `{MODEL_NAME}`")

    # Input
    sentence = st.text_area(
        "Enter a sentence to evaluate:",
        placeholder="e.g. I will finish this project no matter what it takes.",
        height=100
    )

    run_btn = st.button("▶ Run Evaluation", type="primary", use_container_width=True)

    if run_btn:
        if not sentence.strip():
            st.warning("Please enter a sentence before running.")
            st.stop()

        st.info(f"Evaluating **{len(facets)} facets** in {(len(facets) + BATCH_SIZE - 1) // BATCH_SIZE} batches…")

        try:
            df = evaluate_sentence(sentence.strip(), facets)
        except RuntimeError as e:
            st.error(f"❌ Error contacting Ollama: {e}")
            st.stop()

        st.success(f"✅ Done! Evaluated {len(df)} facets.")
        st.divider()

        # ── Summary metrics ──────────────────────────────────────────────────
        col1, col2, col3 = st.columns(3)
        col1.metric("Average Score",      f"{df['Score'].mean():.2f} / 5")
        col2.metric("Avg Confidence",     f"{df['Confidence'].mean():.2f}")
        col3.metric("High Confidence (≥0.7)",
                    f"{(df['Confidence'] >= 0.7).sum()} facets")

        st.divider()

        # ── Filters ──────────────────────────────────────────────────────────
        with st.expander("🔍 Filter Results", expanded=False):
            min_score = st.slider("Minimum Score", 1, 5, 1)
            min_conf  = st.slider("Minimum Confidence", 0.0, 1.0, 0.0, step=0.05)

        filtered = df[
            (df["Score"]      >= min_score) &
            (df["Confidence"] >= min_conf)
        ].reset_index(drop=True)

        # ── Results table ────────────────────────────────────────────────────
        st.subheader(f"📊 Results ({len(filtered)} facets shown)")
        st.dataframe(
            filtered.style
                .background_gradient(subset=["Score"],      cmap="RdYlGn", vmin=1, vmax=5)
                .background_gradient(subset=["Confidence"], cmap="Blues",  vmin=0, vmax=1)
                .format({"Confidence": "{:.2f}"}),
            use_container_width=True,
            height=600
        )

        # ── Download button ───────────────────────────────────────────────────
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button(
            label="⬇ Download Full Results as CSV",
            data=csv_bytes,
            file_name="facet_evaluation_results.csv",
            mime="text/csv",
            use_container_width=True
        )


if __name__ == "__main__":
    main()
