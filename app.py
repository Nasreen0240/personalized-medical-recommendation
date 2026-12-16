"""Flask web application for the Educational Personalized Medical Recommendation Prototype."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, render_template, request

from recommender.database import MedicalKnowledgeRepository
from recommender.nlp import TFIDFRecommender


def create_app(db_path: str | Path | None = None) -> Flask:
    """Create and configure the Flask recommendation application."""
    app = Flask(__name__)
    resolved_db = db_path or os.environ.get("MEDICAL_REC_DB_PATH", "medical_recommender.db")
    repo = MedicalKnowledgeRepository(resolved_db)
    engine = TFIDFRecommender(repo.list_guidance_items())

    def render_page(**context: object) -> str:
        return render_template(
            "index.html",
            categories=repo.list_categories(),
            analytics=repo.category_analytics(),
            recent_queries=repo.recent_queries(limit=8),
            **context,
        )

    @app.get("/")
    def index() -> str:
        return render_page()

    @app.post("/recommend")
    def recommend() -> tuple[str, int] | str:
        query_text = request.form.get("query", "").strip()
        selected_category = request.form.get("category", "").strip()

        if not query_text:
            return (
                render_page(
                    error_message="Please enter symptoms or wellness topics to search.",
                    query_text=query_text,
                    selected_category=selected_category,
                ),
                400,
            )

        results = engine.recommend(
            query_text=query_text,
            category_filter=selected_category,
            top_k=3,
        )

        if results:
            top = results[0]
            repo.log_query(query_text, top.item_id, top.similarity_score)
        else:
            repo.log_query(query_text, None, 0.0)

        return render_page(
            results=results,
            query_text=query_text,
            selected_category=selected_category,
            searched=True,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
