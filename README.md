# Personalized Medical Recommendation Prototype (Educational Companion)

An educational **Natural Language Processing (NLP)** and **NumPy TF-IDF** recommendation prototype built in **Python, Flask, Jinja, and SQLite**, accompanying the **ICA6NT 2026** conference paper presentation:

> *"A Comprehensive Review of Personalized Medical Recommendation System"* — Ane Nasreen (ICA6NT 2026)

> **Important Disclaimer:** This repository is a **newly developed educational software prototype** created strictly for learning and portfolio demonstration. It does **not** provide medical advice, diagnosis, or clinical treatment, and reports no fabricated clinical accuracy benchmarks.

---

## Architecture & Highlights

- **Custom NLP & NumPy TF-IDF Engine (`recommender/nlp.py`):**
  - Generator-based regex tokenization and stopword filtering.
  - TF-IDF matrix construction and L2-normalized cosine similarity ranking implemented directly with **NumPy**.
- **Normalized SQLite Schema (`recommender/database.py`):**
  - Relational tables (`categories`, `guidance_items`, `query_logs`) linked via Primary Keys and Foreign Keys.
  - Uses `INNER JOIN`, `LEFT JOIN`, `GROUP BY`, `COUNT`, and `AVG` aggregate queries.
- **Flask + Jinja Web Interface (`app.py`, `templates/index.html`, `static/styles.css`):**
  - Enter natural-language symptom descriptions or wellness queries to explore ranked educational guidance topics and category analytics.

---

## Tech Stack

- **Backend:** Python, Flask, Jinja
- **NLP & Vector Math:** NumPy
- **Database:** SQLite (SQL joins, primary/foreign keys, aggregate functions)
- **Frontend:** HTML, CSS

---

## Local Setup & Usage

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Running Tests

```bash
python -m unittest discover -s tests -v
```
