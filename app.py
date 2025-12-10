from flask import Flask, render_template, request, redirect, url_for
import csv
import os
from collections import Counter
import io
from datetime import datetime
import re

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONTACTS_FILE = os.path.join(BASE_DIR, "contacts.csv")


def init_contacts_file():
    """Ensure contacts CSV file exists with header."""
    if not os.path.exists(CONTACTS_FILE):
        with open(CONTACTS_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Phone", "CreatedAt"])


def load_contacts():
    """Load contacts from CSV and assign a simple integer id to each."""
    contacts = []
    if not os.path.exists(CONTACTS_FILE):
        return contacts

    with open(CONTACTS_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for idx, row in enumerate(reader):
            if len(row) >= 3:
                contacts.append({
                    "id": idx,
                    "name": row[0],
                    "phone": row[1],
                    "created_at": row[2],
                })
    return contacts


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/csv-cleaner", methods=["GET", "POST"])
def csv_cleaner():
    summary = None
    error_message = None
    preview_headers = None
    preview_rows = None
    column_stats = None
    ml_info = None  # info about auto ML model

    if request.method == "POST":
        file = request.files.get("csv_file")

        if not file or not file.filename:
            error_message = "Please select a CSV file."
        elif not file.filename.lower().endswith(".csv"):
            error_message = "Only CSV files are allowed."
        else:
            try:
                data = file.read().decode("utf-8", errors="ignore")
                reader = csv.reader(io.StringIO(data))
                rows = list(reader)

                total_rows = len(rows)
                clean_rows = [row for row in rows if any(cell.strip() for cell in row)]
                cleaned_rows = len(clean_rows)
                removed_rows = total_rows - cleaned_rows

                if cleaned_rows > 0:
                    header = clean_rows[0]
                    data_rows = clean_rows[1:]
                    num_cols = len(header)

                    # ---------- column stats ----------
                    column_stats = []
                    missing_cells = 0

                    # init stats
                    for col_idx in range(num_cols):
                        column_stats.append({
                            "name": header[col_idx],
                            "total": len(data_rows),
                            "empty": 0,
                            "non_empty": 0,
                            "is_numeric": True,
                            "min": None,
                            "max": None,
                            "avg": None,
                        })

                    for row in data_rows:
                        if len(row) < num_cols:
                            row = row + [""] * (num_cols - len(row))
                        for col_idx, cell in enumerate(row):
                            cell_stripped = cell.strip()
                            if not cell_stripped:
                                column_stats[col_idx]["empty"] += 1
                                missing_cells += 1
                                continue
                            column_stats[col_idx]["non_empty"] += 1
                            if column_stats[col_idx]["is_numeric"]:
                                try:
                                    val = float(cell_stripped)
                                    stats = column_stats[col_idx]
                                    if stats["min"] is None or val < stats["min"]:
                                        stats["min"] = val
                                    if stats["max"] is None or val > stats["max"]:
                                        stats["max"] = val
                                    if "sum" not in stats:
                                        stats["sum"] = 0.0
                                    stats["sum"] += val
                                except ValueError:
                                    column_stats[col_idx]["is_numeric"] = False

                    for stats in column_stats:
                        if stats["is_numeric"] and stats["non_empty"] > 0 and "sum" in stats:
                            stats["avg"] = stats["sum"] / stats["non_empty"]
                        if "sum" in stats:
                            del stats["sum"]

                    preview_headers = header
                    preview_rows = data_rows[:10]
                else:
                    missing_cells = 0

                summary = {
                    "total_rows": total_rows,
                    "cleaned_rows": cleaned_rows,
                    "removed_rows": removed_rows,
                    "missing_cells": missing_cells,
                }

                # ---------- Auto ML part (scikit-learn) ----------
                try:
                    # Use pandas to read entire CSV
                    df = pd.read_csv(io.StringIO(data))
                    if df.shape[1] >= 2:
                        # assume last column is target
                        target_col = df.columns[-1]
                        X = df.iloc[:, :-1]
                        y = df[target_col]

                        # keep only numeric features
                        X = X.select_dtypes(include="number").copy()
                        if X.shape[1] > 0:
                            # drop rows with missing values
                            valid = X.notna().all(axis=1) & y.notna()
                            X = X[valid]
                            y = y[valid]

                            if len(X) >= 10:  # need some rows
                                # Classification if target has few unique values
                                if y.nunique() <= 10:
                                    # simple classification model
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X, y, test_size=0.2, random_state=42
                                    )
                                    clf = LogisticRegression(max_iter=1000)
                                    clf.fit(X_train, y_train)
                                    preds = clf.predict(X_test)
                                    acc = accuracy_score(y_test, preds)
                                    ml_info = {
                                        "type": "classification",
                                        "target": target_col,
                                        "metric_name": "Accuracy",
                                        "score": acc,
                                        "samples": len(X),
                                    }
                                else:
                                    # regression model
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X, y, test_size=0.2, random_state=42
                                    )
                                    reg = RandomForestRegressor(random_state=42, n_estimators=80)
                                    reg.fit(X_train, y_train)
                                    preds = reg.predict(X_test)
                                    r2 = r2_score(y_test, preds)
                                    ml_info = {
                                        "type": "regression",
                                        "target": target_col,
                                        "metric_name": "R² score",
                                        "score": r2,
                                        "samples": len(X),
                                    }
                except Exception:
                    # if anything fails, we just skip ML info
                    ml_info = None

            except Exception:
                error_message = "Error processing the file."

    return render_template(
        "csv_cleaner.html",
        summary=summary,
        error_message=error_message,
        preview_headers=preview_headers,
        preview_rows=preview_rows,
        column_stats=column_stats,
        ml_info=ml_info,
    )

@app.route("/contacts", methods=["GET", "POST"])
def contacts():
    init_contacts_file()

    if request.method == "POST":
        # Add new contact
        name = request.form.get("name", "").strip()
        phone = request.form.get("phone", "").strip()

        if name and phone:
            with open(CONTACTS_FILE, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([name, phone, datetime.now().strftime("%Y-%m-%d %H:%M")])

        return redirect(url_for("contacts"))

    # GET: list + search
    query = request.args.get("q", "").strip().lower()
    contacts_list = load_contacts()

    if query:
        filtered = []
        for c in contacts_list:
            if query in c["name"].lower() or query in c["phone"].lower():
                filtered.append(c)
        contacts_list = filtered

    return render_template("contacts.html", contacts=contacts_list, query=query)

@app.route("/contacts/delete/<int:contact_id>", methods=["POST"])
def delete_contact(contact_id):
    init_contacts_file()
    contacts_list = load_contacts()

    # Rebuild CSV without the deleted contact
    with open(CONTACTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Phone", "CreatedAt"])
        for c in contacts_list:
            if c["id"] != contact_id:
                writer.writerow([c["name"], c["phone"], c["created_at"]])

    return redirect(url_for("contacts"))


@app.route("/keywords", methods=["GET", "POST"])
def keywords():
    result = None
    original_text = ""
    stats = None
    highlighted_html = None
    summary_sentences = None

    STOPWORDS = {
        "the", "is", "are", "a", "an", "and", "or", "of", "to",
        "in", "on", "for", "with", "this", "that", "it", "at"
    }

    if request.method == "POST":
        original_text = request.form.get("text", "")
        ignore_common = request.form.get("ignore_common") == "on"

        # split text into words
        raw_words = [w.strip(".,!?;:()[]\"'") for w in original_text.split()]
        cleaned_words = [w for w in raw_words if w]

        total_words = len(cleaned_words)

        normalized = [w.lower() for w in cleaned_words]
        if ignore_common:
            normalized = [w for w in normalized if w not in STOPWORDS]

        counts = Counter(normalized)
        result = counts.most_common(15)
        unique_words = len(set(normalized)) if normalized else 0

        stats = {
            "total_words": total_words,
            "analyzed_words": len(normalized),
            "unique_words": unique_words,
            "ignore_common": ignore_common,
        }

        # highlight top words
        top_words = {w for w, _ in result}
        highlighted_parts = []
        for original_word in cleaned_words:
            stripped = original_word.strip(".,!?;:()[]\"'")
            lower = stripped.lower()
            if lower in top_words and stripped:
                highlighted_parts.append(f"<mark>{original_word}</mark>")
            else:
                highlighted_parts.append(original_word)
        highlighted_html = " ".join(highlighted_parts)

        # ---------- simple extractive summary using TF-IDF ----------
        # split into sentences (rough)
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', original_text) if s.strip()]
        if len(sentences) > 1:
            try:
                vectorizer = TfidfVectorizer(stop_words="english")
                tfidf_matrix = vectorizer.fit_transform(sentences)
                # sentence score = sum of tf-idf values
                import numpy as np
                scores = tfidf_matrix.sum(axis=1).A.ravel()
                # top 3 sentences
                top_idx = scores.argsort()[::-1][:3]
                summary_sentences = [sentences[i] for i in top_idx]
            except Exception:
                summary_sentences = None

    return render_template(
        "keywords.html",
        result=result,
        original_text=original_text,
        stats=stats,
        highlighted_html=highlighted_html,
        summary_sentences=summary_sentences,
    )

if __name__ == "__main__":
    app.run()