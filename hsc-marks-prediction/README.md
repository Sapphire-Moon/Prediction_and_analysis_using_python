# HSC Result Predictor

Predicts a Bangladeshi student's HSC GPA from their SSC result, family background and lifestyle, and shows which factors matter most.

**Live demo:** [HSC Result Predictor on Hugging Face](https://huggingface.co/spaces/Sapphire-Moon/HSC-Result-Predictor)

## What it does

- Takes 14 details about a student: SSC GPA, age, gender, home area, family size, parents' status, parents' education and jobs, relationship status, smoking, tuition fee and time spent with friends
- Predicts the student's **HSC GPA** (kept between 0.00 and 5.00)
- Shows a chart of the **top 10 factors** the model relies on most
- Runs as a web app built with Gradio, hosted free on Hugging Face Spaces

## Dataset

`bangladesh_student_performance_2018.csv`: 2,018 students, 16 columns, no missing values.

| Column | Meaning | Values |
|---|---|---|
| `hsc_result` | **Target:** HSC GPA | 2.00 to 5.00 (average 3.20) |
| `ssc_result` | SSC GPA | 2.00 to 5.00 (average 3.79) |
| `gender` | Gender | M, F |
| `age` | Age in years | 17 to 19 |
| `address` | Home area | Urban, Rural |
| `famsize` | Family size | GT3 (more than 3), LE3 (3 or fewer) |
| `Pstatus` | Parents living together | Together, Apart |
| `M_Edu`, `F_Edu` | Mother's and father's education level | 0 (none) to 4 (highest) |
| `M_Job`, `F_Job` | Mother's and father's job | At_home, Health, Services, Teacher, Business, Farmer, Other |
| `relationship` | In a romantic relationship | Yes, No |
| `smoker` | Smokes | Yes, No |
| `tuition_fee` | Yearly tuition fee in BDT | 25,102 to 129,168 |
| `time_friends` | Time spent with friends | 1 (very little) to 5 (a lot) |
| `date` | Survey date | One date only (29/04/2018), so it is dropped |

## How the model works

1. **Clean and prepare features**
    - `date` is removed, because every row has the same date.
    - `Total_Parent_Edu` = mother's + father's education level, a single "family education" signal.
    - `tuition_fee` is log-transformed (`log1p`), so a few very high fees do not dominate.
2. **Preprocessing pipeline** (scikit-learn `ColumnTransformer`)
    - Number columns: fill gaps with the median, then scale with `StandardScaler`.
    - Text columns: fill gaps with the most common value, then one-hot encode.
3. **Model:** an **XGBoost regressor** (500 trees, learning rate 0.05, max depth 6), saved together with the preprocessing as one `Pipeline`, so new students are prepared exactly like the training data.
4. **Evaluation:** 80% of students for training, 20% (404 students) held out for testing.

## Results

Scores on the 404 held-out test students. Lower RMSE and MAE are better; R-squared closer to 1 is better.

| Model | RMSE (GPA) | MAE (GPA) | R-squared |
|---|---|---|---|
| Baseline: always predict the average GPA | 0.613 | - | - |
| Linear Regression on SSC GPA only | 0.190 | 0.153 | 0.904 |
| **XGBoost with all features (this app)** | **0.136** | **0.108** | **0.951** |

On average, the prediction is about **0.11 GPA points** away from the real HSC result.

## What drives the prediction

| Factor | Share of model importance |
|---|---|
| SSC GPA | 0.56 |
| Relationship status (Yes / No) | 0.05 each |
| Time with friends | 0.04 |
| Total parental education | 0.03 |
| Father's job: Teacher | 0.02 |
| Tuition fee | 0.02 |

**The honest reading:** SSC GPA is by far the strongest signal (its correlation with HSC GPA is 0.95). SSC alone already explains about 90% of the variation in HSC results. The other factors improve the prediction further, cutting the typical error from 0.19 to 0.14 GPA points.

## Files

| File | What it is |
|---|---|
| `app.py` | The Gradio web app: input form, prediction and importance chart |
| `rf_train.py` | Trains the XGBoost pipeline and saves the model and feature importances |
| `student_rf_pipeline.pkl` | The trained pipeline (the name is kept from an earlier Random Forest version; the model inside is XGBoost) |
| `feature_importance.pkl` | Feature names and importance scores used for the chart |
| `bangladesh_student_performance_2018.csv` | The dataset |
| `requirements.txt` | Python packages needed |

## Run it on your computer

~~~powershell
cd hsc-marks-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python rf_train.py                    # Optional: retrain the model
python app.py                         # Opens the app in your browser
~~~

## Limitations

- **Importance is global, not personal.** The chart shows which factors matter most across all students; it is the same chart for everyone, not an explanation of one student's prediction.
- **Correlation, not cause.** The model finds patterns such as "students in a relationship score differently"; it does not show that one causes the other.
- **One small dataset.** 2,018 students surveyed on a single date; results may differ for other years, boards or schools.
- **For learning only.** Some inputs (relationship status, smoking) are personal. The app should not be used to judge or label real students.

## Built with

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, Gradio and Hugging Face Spaces.
