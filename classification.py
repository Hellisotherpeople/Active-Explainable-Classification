"""Active Explainable Classification (AEC) — model training, LIME explanation, and CLI.

Modernized for Python 3.10+ and scikit-learn 1.4+. Trains interpretable
document classifiers on competitive debate evidence cards (such as the bundled
``card_classification.csv``), scores prediction uncertainty for active learning,
and produces local LIME-style word-level explanations (terminal + HTML).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import html
from pathlib import Path
import re
import string
import sys
from typing import Callable, Sequence

import inspect
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

DEFAULT_DATASET = Path(__file__).with_name("card_classification.csv")

DEMO_QUERY = (
    "Expanding renewable solar deployment and carbon pricing prevents irreversible "
    "ecological collapse, ocean acidification, and runaway global climate warming."
)


def parse_string(text: str) -> str:
    """Lowercase and strip non-ASCII-letter characters while normalizing spaces."""
    cleaned = "".join(
        c.lower() for c in text if c in string.ascii_letters or c in string.whitespace
    )
    return " ".join(cleaned.split())


def _is_valid_label(token: str) -> bool:
    t = token.strip()
    return 1 <= len(t) <= 16 and " " not in t and t.replace("_", "").replace("-", "").isalnum()


def load_card_dataset(
    csv_path: Path | str = DEFAULT_DATASET,
    *,
    min_class_count: int = 2,
    deduplicate: bool = True,
) -> tuple[list[str], list[str]]:
    """Load (texts, labels) from a ``card_classification.csv`` file.

    Handles both standard ``label,text`` rows and malformed rows cleanly
    without mutating the source dataset.
    """
    path = Path(csv_path)
    raw_texts: list[str] = []
    raw_labels: list[str] = []
    seen_texts: set[str] = set()

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            label = row[0].strip()
            if not _is_valid_label(label):
                continue
            # If row[1] is long card text (missing-newline artifact), use row[1];
            # otherwise take the final column as card text.
            text = row[1].strip() if (len(row) > 2 and not _is_valid_label(row[1])) else row[-1].strip()
            if not text:
                continue
            if deduplicate:
                norm = parse_string(text)
                if norm in seen_texts:
                    continue
                seen_texts.add(norm)
            raw_labels.append(label)
            raw_texts.append(text)

    counts = Counter(raw_labels)
    texts: list[str] = []
    labels: list[str] = []
    for text, label in zip(raw_texts, raw_labels):
        if counts[label] >= min_class_count:
            texts.append(text)
            labels.append(label)

    return texts, labels


def build_pipeline(model_type: str = "logreg", max_features: int = 5000) -> Pipeline:
    """Create a scikit-learn TF-IDF + classifier pipeline supporting predict_proba."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
    )
    if model_type == "logreg":
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kw = {"alpha": 0.25} if "alpha" in lr_params else {"C": 4.0}
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, **reg_kw)
    elif model_type == "sgd":
        clf = SGDClassifier(loss="log_loss", max_iter=1000, random_state=42)
    elif model_type == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=42)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def uncertainty_scores(probas: np.ndarray, strategy: str = "entropy") -> np.ndarray:
    """Compute per-sample uncertainty scores for active learning query selection."""
    clipped = np.clip(probas, 1e-12, 1.0)
    if strategy == "least_confidence":
        return 1.0 - np.max(clipped, axis=1)
    if strategy == "margin":
        if clipped.shape[1] < 2:
            return np.zeros(clipped.shape[0])
        part = np.sort(clipped, axis=1)
        return 1.0 - (part[:, -1] - part[:, -2])
    # Normalized Shannon entropy
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    denom = np.log(max(clipped.shape[1], 2))
    return entropy / denom


def explain_text_lime(
    predict_proba: Callable[[Sequence[str]], np.ndarray],
    classes: Sequence[str],
    text: str,
    *,
    target_class: str | None = None,
    n_samples: int = 200,
    top_k: int = 10,
    random_state: int = 42,
) -> dict[str, object]:
    """LIME-style local perturbation explainer over whitespace tokens."""
    tokens = re.findall(r"[A-Za-z0-9']+|\S", text)
    word_indices = [i for i, tok in enumerate(tokens) if re.match(r"[A-Za-z0-9']+", tok)]

    base_probs = np.asarray(predict_proba([text]))[0]
    pred_idx = int(np.argmax(base_probs))
    pred_label = str(classes[pred_idx])
    target_idx = list(classes).index(target_class) if target_class in classes else pred_idx

    if not word_indices:
        return {
            "predicted_label": pred_label,
            "target_label": str(classes[target_idx]),
            "probabilities": {str(c): float(p) for c, p in zip(classes, base_probs)},
            "weights": [],
        }

    # Map unique lowercase words to positions for interpretable token-level weights
    unique_words: list[str] = []
    word_to_col: dict[str, int] = {}
    for pos in word_indices:
        w = tokens[pos].lower()
        if w not in word_to_col:
            word_to_col[w] = len(unique_words)
            unique_words.append(w)

    n_feat = len(unique_words)
    rng = np.random.default_rng(random_state)
    masks = np.ones((n_samples, n_feat), dtype=np.float64)
    perturbed_texts: list[str] = [text]

    for row in range(1, n_samples):
        keep_prob = rng.uniform(0.35, 0.9)
        mask = (rng.random(n_feat) < keep_prob).astype(np.float64)
        if mask.sum() == 0:
            mask[rng.integers(0, n_feat)] = 1.0
        masks[row] = mask
        kept = [
            tok
            for i, tok in enumerate(tokens)
            if (i not in word_indices) or mask[word_to_col[tok.lower()]] > 0.5
        ]
        perturbed_texts.append(" ".join(kept))

    probs = np.asarray(predict_proba(perturbed_texts))[:, target_idx]

    # Cosine kernel distance from the original all-ones mask
    row_norms = np.linalg.norm(masks, axis=1)
    orig_norm = np.sqrt(n_feat)
    cos_sim = masks.sum(axis=1) / np.maximum(row_norms * orig_norm, 1e-12)
    distances = 1.0 - cos_sim
    kernel_width = 0.25
    sample_weights = np.exp(-(distances**2) / (kernel_width**2))

    surrogate = Ridge(alpha=1.0, random_state=random_state)
    surrogate.fit(masks, probs, sample_weight=sample_weights)
    coefs = surrogate.coef_

    ranked = sorted(
        zip(unique_words, map(float, coefs)),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )[:top_k]

    return {
        "predicted_label": pred_label,
        "target_label": str(classes[target_idx]),
        "probabilities": {str(c): float(p) for c, p in zip(classes, base_probs)},
        "weights": ranked,
    }


def render_explanation_html(text: str, explanation: dict[str, object]) -> str:
    """Render a self-contained HTML highlight visualization of token weights."""
    weights: dict[str, float] = dict(explanation["weights"])  # type: ignore[arg-type]
    max_abs = max((abs(v) for v in weights.values()), default=1.0) or 1.0

    parts = []
    for tok in re.findall(r"\w+|\W+", text):
        w = weights.get(tok.lower(), 0.0)
        escaped = html.escape(tok)
        if abs(w) > 1e-4:
            alpha = min(0.85, 0.18 + 0.67 * (abs(w) / max_abs))
            rgb = "46, 160, 67" if w > 0 else "218, 54, 51"
            parts.append(
                f'<span style="background:rgba({rgb},{alpha:.2f});padding:1px 3px;'
                f'border-radius:3px" title="{w:+.4f}">{escaped}</span>'
            )
        else:
            parts.append(escaped)

    probs = explanation["probabilities"]
    top_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5]  # type: ignore[union-attr]
    prob_items = "".join(
        f"<li><strong>{html.escape(k)}</strong>: {v:.3f}</li>" for k, v in top_probs
    )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Active Explainable Classification</title></head>"
        "<body style='font-family:system-ui,sans-serif;max-width:780px;margin:2rem auto;line-height:1.6'>"
        f"<h2>Prediction: {html.escape(str(explanation['predicted_label']))}</h2>"
        f"<p>Explained class: <strong>{html.escape(str(explanation['target_label']))}</strong></p>"
        f"<p>{''.join(parts)}</p>"
        f"<h3>Top Class Probabilities</h3><ul>{prob_items}</ul>"
        "</body></html>"
    )


def run_demo(
    data_path: Path,
    *,
    model_type: str = "logreg",
    predict_text: str | None = None,
    export_html: Path | None = None,
    save_model: Path | None = None,
) -> int:
    """Train on card_classification.csv, report metrics, uncertainty, and LIME explanation."""
    texts, labels = load_card_dataset(data_path)
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=42
    )

    pipe = build_pipeline(model_type=model_type)
    pipe.fit(X_train, y_train)
    val_preds = pipe.predict(X_val)
    val_probs = pipe.predict_proba(X_val)
    acc = accuracy_score(y_val, val_preds)

    print(
        f"Active-Explainable-Classification — {len(texts)} debate cards across "
        f"{len(set(labels))} classes ({model_type})"
    )
    print(f"Holdout validation accuracy ({len(X_val)} cards): {acc:.3f}\n")
    print(classification_report(y_val, val_preds, zero_division=0))

    unc = uncertainty_scores(val_probs, strategy="entropy")
    most_uncertain = np.argsort(unc)[::-1][:3]
    print("Top active-learning candidates (highest prediction entropy):")
    for idx in most_uncertain:
        snippet = " ".join(X_val[idx].split())[:95]
        print(
            f"  [entropy={unc[idx]:.3f}] pred={val_preds[idx]} true={y_val[idx]} | {snippet}..."
        )

    sample_text = predict_text or DEMO_QUERY
    explanation = explain_text_lime(
        pipe.predict_proba, pipe.classes_, sample_text, n_samples=200, top_k=8
    )
    probs = explanation["probabilities"]
    top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]  # type: ignore[union-attr]
    print(f"\nLIME Explanation for sample text -> predicted: {explanation['predicted_label']}")
    print("  Top probabilities:", ", ".join(f"{k}={v:.3f}" for k, v in top3))
    print(
        "  Top token weights:",
        ", ".join(f"{tok} ({w:+.3f})" for tok, w in explanation["weights"]),  # type: ignore[arg-type]
    )

    if export_html is not None:
        export_html.parent.mkdir(parents=True, exist_ok=True)
        export_html.write_text(render_explanation_html(sample_text, explanation), encoding="utf-8")
        print(f"\nWrote HTML explanation to {export_html}")

    if save_model is not None:
        save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, save_model)
        print(f"Saved model pipeline to {save_model}")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aec",
        description="Active learning and LIME-style explainable classification for debate evidence cards.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Train/evaluate on card_classification.csv, rank uncertain cards, and run LIME explanation.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to labeled CSV dataset (default: bundled card_classification.csv).",
    )
    parser.add_argument(
        "--model",
        choices=["logreg", "sgd", "mlp"],
        default="logreg",
        help="Classifier family (default: logreg).",
    )
    parser.add_argument(
        "--predict",
        help="Classify and explain a custom document string.",
    )
    parser.add_argument(
        "--export-html",
        type=Path,
        default=None,
        help="Export LIME token highlights as a standalone HTML file.",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Save the trained scikit-learn pipeline via joblib.",
    )
    parser.add_argument(
        "--load-model",
        type=Path,
        default=None,
        help="Load a previously saved joblib pipeline for --predict.",
    )
    parser.add_argument(
        "--active",
        action="store_true",
        help="Launch interactive active-learning labeling loop (docu_learn).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.active:
        from docu_learn import run_active_loop

        return run_active_loop(
            data_path=args.data,
            model_path=args.load_model,
            save_model=args.save_model,
            export_html=args.export_html,
            model_type=args.model,
        )

    if args.load_model and args.predict:
        pipe = joblib.load(args.load_model)
        explanation = explain_text_lime(pipe.predict_proba, pipe.classes_, args.predict)
        print(f"Predicted label: {explanation['predicted_label']}")
        for tok, w in explanation["weights"]:  # type: ignore[union-attr]
            print(f"  {tok:20s} {w:+.4f}")
        if args.export_html:
            args.export_html.write_text(
                render_explanation_html(args.predict, explanation), encoding="utf-8"
            )
        return 0

    if args.demo or args.predict:
        return run_demo(
            args.data,
            model_type=args.model,
            predict_text=args.predict,
            export_html=args.export_html,
            save_model=args.save_model,
        )

    print(
        "Error: pass --demo, --predict '<text>', or --active. Run `aec --help` for options.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
