# Project 2 · Classifier Visualization

**Course:** Python Programming · Shenzhen University  
**Author:** 谢宇 (2025681026) · 人工智能学院  
**Report:** [`report/main.pdf`](report/main.pdf) · **LaTeX source:** [`report/main.tex`](report/main.tex)

This repository contains my submission for Project 2. It visualizes fitted classifiers on the Iris dataset with Matplotlib: 2D decision regions and probability maps, a 3D decision plane, a 3D probability field, and a saved-state replay extension.

The original assignment description is preserved in [`ASSIGNMENT.md`](ASSIGNMENT.md).

## Results

| Model | Validation accuracy (45 held-out) | Errors / 45 | Boundary |
| --- | ---: | ---: | --- |
| Logistic regression | 91.1% | 4 | Linear, smooth |
| Random forest (100 trees) | 95.6% | 2 | Piecewise constant |

The saved-state replay reaches 26.7% validation accuracy at epoch 0, 68.9% at epoch 15, and 91.1% at epoch 300.

## What is implemented

- **Task 1 — 2D regions and probabilities**
  - `plot_regions` in `tasks.py`: discrete species fills, observed-flower legend, species colour bar, petal-length/petal-width axes in cm.
  - `plot_probabilities` in `tasks.py`: one panel per species, shared 0–1 viridis scale, `P(species)` titles and colour bars.
  - Both classifiers use the same 105/45 split and the same 160×120 raw-centimetre grid.
- **Task 2 — 3D decision plane**
  - `plot_boundary_3d` in `tasks.py`: plane `P(virginica) = 0.5` from the binary logistic coefficients, clipped to the 3D axes box with Sutherland–Hodgman polygon clipping so the petal-width axis is not stretched.
- **Task 3 — 3D probability field**
  - `plot_probability_3d` in `tasks.py`: a 14³ coloured probe grid, fixed 0–1 viridis scale, `P(virginica)` colour bar, and the virginica column looked up from `model.classes_`.
- **Task 4 — saved-state replay**
  - `extension.py` + `draw_frame` in `tasks.py`: replays the 301 saved `(weights, biases)` states without retraining. Produces a 2×2 static figure and a GIF.
  - Epochs 0, 15 and 300 are shown in the static figure; every fifth state is used in the GIF.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

python main.py --completed
python extension.py
```

On Git Bash / macOS / Linux, use `.venv/Scripts/python.exe` or `source .venv/bin/activate` as appropriate.

`main.py --completed` fits the models and generates the six core figures. It **does not** call the Task 4 hook; run `extension.py` separately for `learning_replay.png` and `learning_replay.gif`.

## Outputs

| File | What it shows |
| --- | --- |
| `outputs/logistic_regions.png` | 2D decision regions for logistic regression |
| `outputs/forest_regions.png` | 2D decision regions for random forest |
| `outputs/logistic_probabilities.png` | Per-species probabilities for logistic regression |
| `outputs/forest_probabilities.png` | Per-species probabilities for random forest |
| `outputs/boundary_3d.png` | 3D plane where `P(virginica) = 0.5` |
| `outputs/probability_3d.png` | 3D probe grid coloured by `P(virginica)` |
| `outputs/learning_replay.png` | Epochs 0/15/300 and the accuracy history |
| `outputs/learning_replay.gif` | Animation of the saved states |

## Repository layout

```text
.
├── README.md                  # this file
├── ASSIGNMENT.md              # original course assignment
├── tasks.py                   # Tasks 1–4 plotting functions
├── main.py                    # supplied data/model pipeline
├── extension.py               # Task 4 saved-state replay
├── requirements.txt
├── data/
│   ├── learning_states.npz    # (301, 2, 3) weights, (301, 3) biases
│   └── learning_history.csv   # 301 epochs
├── outputs/                   # six core figures + two extension outputs
└── report/
    ├── main.tex               # SZU experiment report template (XeLaTeX)
    ├── main.pdf               # compiled report
    ├── figures/               # figures copied from outputs/
    └── overleaf_project.zip   # ready to upload to Overleaf
```

## Report and Overleaf

The report uses the [SZU Experiment Report Template](https://github.com/ChaoFan996/Experiment-Report-Template-SZU) with the official cover page and section structure. It is written for **XeLaTeX** and uses `xeCJK`; the source falls back to `SimSun` when `Noto Serif CJK SC` is not installed locally.

To use Overleaf:

1. Upload `report/overleaf_project.zip` (or upload `report/main.tex` plus `report/figures/`).
2. Set the compiler to **XeLaTeX**.
3. Compile `main.tex`.

The report body is 4 pages; the full PDF is 6 pages including the official cover and the grading page. Parts I implemented are highlighted in **red** (`\mine{...}` in `main.tex`).

## Submission checklist

- [x] Code: `tasks.py`, `extension.py`
- [x] README: this file
- [x] Report: `report/main.pdf` (body < 5 pages)
- [x] Six core figures + two extension outputs in `outputs/`
- [x] Sufficient comments/docstrings in `tasks.py` and `extension.py`
- [x] Overleaf source and zip: `report/main.tex`, `report/overleaf_project.zip`
- [x] GitHub repository: <https://github.com/XY429429/project2>
- [x] Push the local repository to GitHub

## GitHub

Repository: <https://github.com/XY429429/project2>

For future changes:

```bash
git add .
git commit -m "Describe the change"
git push
```

`.gitignore` excludes `.venv/`, `__pycache__/`, `.idea/` and other local artifacts. Do not commit the virtual environment.

## Notes on the evaluation setup

- The 2D scatter shows all 150 Iris flowers, but the reported 91.1%/95.6% accuracy is computed on the 45 held-out validation flowers. The background regions come from models fitted on the 105 training flowers.
- The 3D model is fitted on all 100 non-setosa flowers in raw centimetres; the 3D views are views of the fitted geometry, not a validation result.
- The 3D probe grid is a set of synthetic model inputs, not observed flowers.
- The random forest predicts setosa in the bottom-right corner (petal length > 5 cm, petal width < 0.6 cm). This is an extrapolation artifact of tree models, not a plotting bug; the report discusses it as an example of an error/overlap pattern.
