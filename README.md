# Active-Explainable-Classification
A set of tools for leveraging active learning and LIME-style model explainability for efficient document classification over competitive debate evidence.

Note: A hosted webapp implementing much of this workflow can be found here: https://huggingface.co/spaces/Hellisotherpeople/Interpretable_Text_Classification_And_Clustering

## Quick Start (`uvx`)

Train and evaluate the explainable classifier on the bundled `card_classification.csv` dataset, rank the highest-uncertainty active learning candidates, and generate a LIME token-weight explanation in one command:

```bash
uvx --from git+https://github.com/Hellisotherpeople/Active-Explainable-Classification aec --demo
```

Classify your own text, export an HTML highlight explanation, or run an interactive active-learning session:

```bash
# Explain a custom document and save a highlighted HTML report
uvx --from git+https://github.com/Hellisotherpeople/Active-Explainable-Classification aec \
  --predict "Carbon pricing accelerates renewable deployment and mitigates climate catastrophe." \
  --export-html explanation.html

# Launch the interactive human-in-the-loop active learning loop
uvx --from git+https://github.com/Hellisotherpeople/Active-Explainable-Classification aec --active --data card_classification.csv
```

## What is this?

One component of automated competitive debate case production:

1. **Sample-efficient document classification with a human in the loop**: rank high-uncertainty cards via prediction entropy so human labeling effort focuses where the model is least confident.
2. **Local LIME-style explainability**: inspect which tokens drive each prediction in the terminal or as highlighted HTML reports.

## Local Development

```bash
uv run pytest
uv run aec --demo
```

## Examples

Toy example of a debate classifier separating debate evidence classes:

![](https://github.com/Hellisotherpeople/Active-Explainable-Classification/blob/master/explaination2.png)

`ANB` = Antiblackness, `CAP` = Capitalism, `ECON` = Economy, `EDU` = Education, `ENV` = Environment, `EX` = Extinction, `FED` = Federalism, `HEG` = Hegemony, `NAT` = Natives, `POL` = Politics, `TOP` = Topicality

Top matrix is a confusion matrix of the validation set; bottom matrix shows per-example classification probabilities:

![](https://github.com/Hellisotherpeople/Active-Explainable-Classification/blob/master/conf_matrix.png)

Interactive active learning workflow — classify, explain, collect ground truth, append to dataset, and update:

![](https://github.com/Hellisotherpeople/Active-Explainable-Classification/blob/master/explaination3.png)

![](https://github.com/Hellisotherpeople/Active-Explainable-Classification/blob/master/explaination.png)
