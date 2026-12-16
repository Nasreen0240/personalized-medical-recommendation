"""Normalized SQLite schema, seed data, joins, and aggregate analytics."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SEED_GUIDANCE: list[tuple[str, str, str, str, str]] = [
    (
        "Respiratory Care",
        "Upper Respiratory & Seasonal Cough Support",
        "cough sore throat nasal congestion sneezing mild fever cold",
        "Educational overview on hydration, rest, and monitoring persistent respiratory symptoms.",
        "Warm fluids, steam inhalation, humidified air, and consulting a clinician if fever persists.",
    ),
    (
        "Digestive Wellness",
        "Hydration & Mild Digestive Discomfort",
        "stomach ache nausea bloating acidity indigestion dehydration",
        "General guidance emphasizing oral rehydration, bland meals, and avoiding trigger foods.",
        "Small balanced meals, adequate electrolyte intake, and medical review for severe pain.",
    ),
    (
        "Neurological Awareness",
        "Tension Headache & Screen Fatigue Management",
        "headache migraine eye strain neck tension light sensitivity fatigue",
        "Awareness notes covering posture breaks, hydration, and tracking headache triggers.",
        "Regular screen breaks, dark quiet rest environment, and clinical evaluation if sudden or severe.",
    ),
    (
        "Musculoskeletal Care",
        "Mild Muscle Strain & Posture Recovery",
        "back pain shoulder stiffness neck pain muscle soreness sprain",
        "Overview of ergonomic posture habits, gentle mobility, and rest intervals.",
        "Ergonomic seating, gentle stretching once acute pain eases, and professional physiotherapy advice.",
    ),
    (
        "Sleep & Stress Hygiene",
        "Sleep Quality & Stress Recovery Habits",
        "insomnia poor sleep stress anxiety tiredness restlessness focus",
        "Educational summary on circadian consistency and evening wind-down routines.",
        "Consistent sleep schedule, reduced late caffeine, and structured relaxation practices.",
    ),
    (
        "Preventive Health",
        "Routine Preventive Checkup & Nutrition Basics",
        "checkup nutrition vitamin weakness immunity annual screening blood pressure",
        "Reference notes on balanced macronutrients, routine screenings, and preventive care.",
        "Regular physical activity, whole-food nutrition, and scheduled annual primary care visits.",
    ),
]


class MedicalKnowledgeRepository:
    """Manages normalized SQLite tables for educational medical guidance and query logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE
                );

                CREATE TABLE IF NOT EXISTS guidance_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category_id INTEGER NOT NULL,
                    title TEXT NOT NULL UNIQUE,
                    symptom_keywords TEXT NOT NULL,
                    guidance_summary TEXT NOT NULL,
                    lifestyle_notes TEXT NOT NULL,
                    FOREIGN KEY (category_id) REFERENCES categories(id)
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    matched_item_id INTEGER,
                    similarity_score REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matched_item_id) REFERENCES guidance_items(id)
                );
                """
            )
            existing = conn.execute("SELECT COUNT(*) AS cnt FROM guidance_items;").fetchone()["cnt"]
            if existing == 0:
                self._seed_data(conn)

    def _seed_data(self, conn: sqlite3.Connection) -> None:
        for category_name, title, keywords, summary, lifestyle in SEED_GUIDANCE:
            conn.execute("INSERT OR IGNORE INTO categories (name) VALUES (?);", (category_name,))
            cat_id = conn.execute(
                "SELECT id FROM categories WHERE name = ?;", (category_name,)
            ).fetchone()["id"]
            conn.execute(
                """
                INSERT OR IGNORE INTO guidance_items (
                    category_id, title, symptom_keywords, guidance_summary, lifestyle_notes
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                (cat_id, title, keywords, summary, lifestyle),
            )

    def list_guidance_items(self) -> list[dict[str, object]]:
        """Return all guidance items joined with their category names."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    g.id,
                    c.name AS category,
                    g.title,
                    g.symptom_keywords,
                    g.guidance_summary,
                    g.lifestyle_notes
                FROM guidance_items g
                INNER JOIN categories c ON c.id = g.category_id
                ORDER BY g.id ASC;
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def list_categories(self) -> list[str]:
        """Return sorted category names."""
        with self._connect() as conn:
            rows = conn.execute("SELECT name FROM categories ORDER BY name ASC;").fetchall()
        return [str(row["name"]) for row in rows]

    def log_query(
        self, query_text: str, matched_item_id: int | None, similarity_score: float
    ) -> None:
        """Persist a recommendation search log linked to the top matched item."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (query_text, matched_item_id, similarity_score, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (query_text, matched_item_id, similarity_score, timestamp),
            )

    def category_analytics(self) -> list[dict[str, object]]:
        """Aggregate query counts and average similarity per category using SQL joins."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.name AS category,
                    COUNT(DISTINCT g.id) AS item_count,
                    COUNT(q.id) AS query_hits,
                    COALESCE(ROUND(AVG(q.similarity_score), 3), 0.0) AS avg_similarity
                FROM categories c
                LEFT JOIN guidance_items g ON g.category_id = c.id
                LEFT JOIN query_logs q ON q.matched_item_id = g.id
                GROUP BY c.id, c.name
                ORDER BY query_hits DESC, c.name ASC;
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_queries(self, limit: int = 8) -> list[dict[str, object]]:
        """Return recent user queries joined with matched item titles."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    q.query_text,
                    COALESCE(g.title, 'No match') AS matched_title,
                    q.similarity_score,
                    q.created_at
                FROM query_logs q
                LEFT JOIN guidance_items g ON g.id = q.matched_item_id
                ORDER BY q.id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
