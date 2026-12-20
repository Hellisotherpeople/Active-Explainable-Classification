"""Interactive human-in-the-loop active learning CLI for debate cards."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import joblib

from classification import (
    DEFAULT_DATASET,
    build_pipeline,
    explain_text_lime,
    load_card_dataset,
    render_explanation_html,
    uncertainty_scores,
)


def run_active_loop(
    *,
    data_path: Path = DEFAULT_DATASET,
    model_path: Path | None = None,
    save_model: Path | None = None,
    export_html: Path | None = None,
    model_type: str = "logreg",
) -> int:
    """Interactively classify, explain, label, and retrain on new debate documents."""
    texts, labels = load_card_dataset(data_path)
    if model_path is not None and model_path.exists():
        pipe = joblib.load(model_path)
    else:
        pipe = build_pipeline(model_type=model_type)
        pipe.fit(texts, labels)

    print(f"Loaded {len(texts)} labeled cards across {len(set(labels))} classes.")
    print("Paste a debate card to classify and explain (type 'stop' or Ctrl-D to exit).")

    while True:
        try:
            doc = input("\nDocument> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting active learning session.")
            break

        if not doc or doc.lower() in {"stop", "quit", "exit"}:
            break

        probs = pipe.predict_proba([doc])
        unc = float(uncertainty_scores(probs, strategy="entropy")[0])
        explanation = explain_text_lime(pipe.predict_proba, pipe.classes_, doc, top_k=8)
        top3 = sorted(
            explanation["probabilities"].items(),  # type: ignore[union-attr]
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]

        print(f"Predicted: {explanation['predicted_label']} (entropy={unc:.3f})")
        print("  Top probabilities:", ", ".join(f"{k}={v:.3f}" for k, v in top3))
        print(
            "  Top token weights:",
            ", ".join(f"{tok} ({w:+.3f})" for tok, w in explanation["weights"]),  # type: ignore[arg-type]
        )

        if export_html is not None:
            export_html.write_text(render_explanation_html(doc, explanation), encoding="utf-8")

        try:
            ground_truth = input("Ground-truth label (Enter to skip, 'stop' to exit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if ground_truth.lower() in {"stop", "quit", "exit"}:
            break
        if not ground_truth:
            continue

        label_tag = ground_truth.split()[0].upper()
        with data_path.open("a", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow([label_tag, doc])
        texts.append(doc)
        labels.append(label_tag)
        pipe.fit(texts, labels)
        print(f"Appended ({label_tag}) and retrained on {len(texts)} cards.")

    if save_model is not None:
        save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, save_model)
        print(f"Saved updated model to {save_model}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive active-learning loop for explainable document classification."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--load-model", type=Path, default=None)
    parser.add_argument("--save-model", type=Path, default=None)
    parser.add_argument("--export-html", type=Path, default=None)
    parser.add_argument("--model", choices=["logreg", "sgd", "mlp"], default="logreg")
    args = parser.parse_args(argv)
    return run_active_loop(
        data_path=args.data,
        model_path=args.load_model,
        save_model=args.save_model,
        export_html=args.export_html,
        model_type=args.model,
    )


if __name__ == "__main__":
    raise SystemExit(main())
