from pathlib import Path

import numpy as np

from classification import (
    DEFAULT_DATASET,
    build_pipeline,
    explain_text_lime,
    load_card_dataset,
    main,
    uncertainty_scores,
)
import docu_learn


def test_load_card_dataset():
    texts, labels = load_card_dataset(DEFAULT_DATASET)
    assert len(texts) >= 150
    assert len(texts) == len(labels)
    assert "HEG" in set(labels)
    assert "ENV" in set(labels)
    assert all(len(lbl) <= 16 and " " not in lbl for lbl in labels)


def test_uncertainty_and_lime_explanation():
    texts, labels = load_card_dataset(DEFAULT_DATASET)
    pipe = build_pipeline("logreg")
    pipe.fit(texts, labels)
    sample = "Global warming and carbon emissions threaten ecosystems and environmental sustainability."
    probs = pipe.predict_proba([sample])
    ent = uncertainty_scores(probs, strategy="entropy")
    assert 0.0 <= float(ent[0]) <= 1.0 + 1e-6

    explanation = explain_text_lime(pipe.predict_proba, pipe.classes_, sample, n_samples=60, top_k=5)
    assert explanation["predicted_label"] in set(labels)
    assert len(explanation["weights"]) > 0
    assert np.isclose(sum(explanation["probabilities"].values()), 1.0, atol=1e-5)


def test_cli_demo_and_html_export(tmp_path: Path, capsys):
    out_html = tmp_path / "exp.html"
    out_model = tmp_path / "aec.joblib"
    rc = main(["--demo", "--export-html", str(out_html), "--save-model", str(out_model)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Holdout validation accuracy" in out
    assert "LIME Explanation" in out
    assert out_html.exists()
    assert out_model.exists()
    assert callable(docu_learn.run_active_loop)
