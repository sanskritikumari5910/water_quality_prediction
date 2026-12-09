# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) | Introduction to Machine Learning**

This project uses water-quality measurements to classify samples as **non-potable (0)** or **potable (1)**. It follows the supplied project brief: inspect and clean the data, visualize distributions and relationships, train classification pipelines, compare test-set metrics, inspect feature importance, and demonstrate a sample prediction.

> **Important limitation:** This is an educational machine-learning exercise. A model prediction is not a laboratory test, water-quality certification, or proof that water is safe to drink. Always use appropriate accredited laboratory testing and applicable public-health guidance.

## Repository contents

| Path | Purpose |
|---|---|
| `data/water_potability.csv` | Dataset used by the notebook and scripts |
| `notebooks/water_quality_prediction.ipynb` | End-to-end, documented and executed analysis notebook |
| `src/train_model.py` | Reproducible training, evaluation, plots, and model export |
| `src/predict.py` | Reusable prediction helper and command-line sample test |
| `app.py` | Optional Streamlit demonstration interface |
| `models/` | Saved fitted pipelines (`.joblib`) |
| `reports/model_metrics.csv` | Held-out test-set comparison table |
| `reports/classification_reports.txt` | Per-model classification reports and confusion matrices |
| `reports/figures/` | Generated charts used in the report and presentation |
| `docs/Project_Report.docx` | Written project report |
| `docs/Submission_Checklist.md` | Last-mile submission checklist |
| `docs/environment_versions.txt` | Python/library versions used for the saved models |
| `presentation/` | Completed VOIS submission presentation and course certificate |

## Dataset and preparation

The supplied CSV contains **3,276 rows and 10 columns**: nine numeric input features (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, and `Turbidity`) and the binary `Potability` target. The target uses 0 for non-potable and 1 for potable.

In the supplied file, missing values occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162). There are no exact duplicate rows. The class counts are 1,998 non-potable and 1,278 potable, so the classes are not balanced. The training script uses a stratified 80/20 split with `random_state=42`; median imputation is inside each model pipeline so its fitted medians are learned from training data only. Logistic Regression also uses standard scaling. Class weights are used to account for the uneven target counts.

## Models

- **Logistic Regression:** median imputation, standard scaling, balanced class weights.
- **Decision Tree:** median imputation, depth limited to 10, minimum leaf size 5, balanced class weights.
- **Random Forest:** median imputation, 400 trees, minimum leaf size 2, balanced subsample weights.

The notebook and script report accuracy, precision, recall, and F1 for the potable class (1), macro F1, ROC AUC, and confusion matrices. The primary saved model is selected using the **potable-class F1-score**. A separate artifact is saved for the model with the highest accuracy. Review the generated `reports/model_metrics.csv` before describing a model as best for a particular metric.

## Run locally

Use Python 3.10 or newer. The included model artifacts were created with the versions listed in `docs/environment_versions.txt`; retrain with the script if a different scikit-learn version cannot load them. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train_model.py
```

Open the analysis notebook:

```bash
jupyter notebook notebooks/water_quality_prediction.ipynb
```

Run the optional interactive demo:

```bash
streamlit run app.py
```

The app uses the saved model and displays a caution that predictions are not laboratory proof.

## Browser-only GitHub upload (no terminal)

1. Download and extract the **GitHub upload ZIP** supplied with this project.
2. Sign in to GitHub and create a new repository, for example `water-quality-potability-prediction`.
3. Open the new repository and select **Add file → Upload files**.
4. Drag the extracted repository files and folders into the upload area. Do not upload the ZIP itself expecting GitHub to unpack it.
5. Enter a commit message such as `Add water potability prediction project` and select **Commit changes**.
6. Open `README.md` in the repository to check that it displays correctly. Copy the repository URL into slide 12 of the presentation before final submission.

## Reproducibility notes

- The split seed is fixed at 42.
- The test set is held out from fitting and is used only for final evaluation.
- Imputation is implemented inside sklearn pipelines to avoid fitting preprocessing on the test set.
- Metrics are specific to this dataset and split; they are not evidence of real-world drinking-water safety or generalization to other locations.

## Credits and submitted materials

The dataset, project brief, VOIS PPT template, and course-completion certificate were supplied with the project request. The presentation preserves the provided template's sequence and includes a slide for the certificate.
