# جولة في الكود (بالعربي)

افتح المشروع في VS Code (File → Open Folder → فولدر `Churn_Project` اللي فيه `run_all.py`). استخدم **Ctrl + P** لفتح أي ملف بالاسم، و**Ctrl + F** للبحث جوّه الملف.

**الفكرة العامة:** `run_all.py` بينادي على باقي الملفات بالترتيب:
`data_prep` (تنضيف) ← `eda` (رسومات) ← `train` (كل التجارب والمقارنة) ← بيحفظ الموديل النهائي.
الملفات الباقية (`features` و`models` و`evaluate` و`tracking` و`plots` و`config`) هي أدوات بيستخدمها `train.py`.

---

## 1) `src/config.py`: الإعدادات في مكان واحد
```python
RANDOM_STATE = 42
VALID_SIZE = 0.20
KNN_TRAIN_SAMPLE = 50_000
SVM_TRAIN_SAMPLE = 15_000
```
- `RANDOM_STATE = 42`: رقم ثابت عشان النتايج تتكرر بنفس الشكل كل مرة.
- `VALID_SIZE = 0.20`: 20% من ملف التدريب بنخبّيهم للاختبار.
- `KNN_TRAIN_SAMPLE` و`SVM_TRAIN_SAMPLE`: KNN وSVM بطيئين على 350 ألف صف، فبندرّبهم على عينة عشوائية. (قولها صراحة في العرض.)
- فيه كمان أسماء الأعمدة ومسارات الفولدرات.

## 2) `src/data_prep.py`: التنضيف
دالة `clean(df)` بتعمل بالترتيب:
1. تغيّر أسماء الأعمدة (`Usage Frequency` ← `usage_frequency`).
2. تشيل الصفوف الفاضية خالص (فيه صف واحد في ملف التدريب).
3. تشيل الصفوف اللي مفيهاش Churn (مش ينفع نتعلم منها).
4. تشيل المكرر (duplicates).
5. تنضّف النصوص (مسافات وحروف كبيرة/صغيرة).
6. تحوّل الأعمدة لأرقام، وأي قيمة مستحيلة (سن أقل من 10 مثلًا) بتتحول لـ NaN.
7. تشيل عمود `customer_id` لأنه مجرد رقم بيعرّف العميل.

وبترجّع كمان "لوج" بعدد الصفوف اللي اتشالت (ده اللي في `eda_summary.json`).

## 3) `src/eda.py`: الاستكشاف
بيرسم 7 رسومات بـ Matplotlib وSeaborn: نسبة المغادرة، التوزيعات، معدل المغادرة حسب كل فئة، الارتباط (correlation)، boxplots، ومقارنة ملف التدريب بملف الاختبار.
الدالة `run_eda` بتحفظ الرسومات في `reports/figures/eda_*.png`.

## 4) `src/features.py`: الـ features الجديدة والـ pipeline
**أ) الأعمدة الجديدة** (الكلاس `FeatureEngineer`):
```python
X["avg_monthly_spend"]       = X["total_spend"] / tenure
X["support_calls_per_month"] = X["support_calls"] / tenure
X["usage_per_spend"]         = X["usage_frequency"] / spend * 100
X["engagement_score"]        = X["usage_frequency"] / (X["last_interaction"] + 1)
```
بالإضافة لـ `tenure_group` و`age_group` (بنقسّم الرقم لفئات بـ `pd.cut`).
**ليه؟** النسب بتقول أكتر من الأرقام الخام.

**ب) الـ pipeline** (الدالة `make_preprocessor`):
- للأرقام: `SimpleImputer(strategy="median")` تملا الناقص بالوسيط، وبعدها `StandardScaler()` توحّد المقياس (لو `scale=True`).
- للفئات: تملا الناقص بالأكتر تكرارًا، وبعدها `OneHotEncoder(handle_unknown="ignore")` تحوّل الكلام لأعمدة 0/1.
- `ColumnTransformer` بيطبّق كل مجموعة خطوات على أعمدتها، و`Pipeline` بيربط الكل.

**ليه pipeline؟** (1) الـ scaler بيتعلم من التدريب بس، فمفيش تسريب (data leakage). (2) نفس الخطوات بتتطبّق وقت الاستخدام الحقيقي.

## 5) `src/models.py`: الموديلات الخمسة
ملف قصير، وفيه قاموس `MODEL_SPECS`:
```python
"LogisticRegression": LogisticRegression(max_iter=2000, ...)
"DecisionTree":       DecisionTreeClassifier(...)
"KNN":                KNeighborsClassifier(n_neighbors=15, ...)
"SVM":                SVC(kernel="rbf", ...)
"GradientBoosting":   HistGradientBoostingClassifier(...)
```
- `needs_scaling=True` للموديلات اللي بتتأثر بحجم الأرقام (Logistic وKNN وSVM)، و`False` للشجرة والـ Boosting.
- الدالة `build_pipeline(name)` بتركّب: [التجهيز] ← [موديل].
- **Gradient Boosting** هنا هو `HistGradientBoostingClassifier` (نسخة scikit-learn السريعة، نفس فكرة XGBoost).

## 6) `src/evaluate.py`: المقاييس
```python
accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
```
الدالة `compute_metrics(y_true, y_pred, y_score, prefix)` بتحسب الخمسة وترجّعهم في قاموس.
الـ `prefix` (زي `"train_"` أو `"test_"` أو `"external_"`) هو اللي بيفرّق أسماء الأعمدة في اللوج.
وفيه دوال الرسم: confusion matrix وROC وprecision-recall.

## 7) `src/train.py`: قلب المشروع
**الدالة `fit_and_score`** (دوّر عليها بـ Ctrl+F): بتعمل لكل تجربة:
1. تدرّب الـ pipeline (`pipe.fit`).
2. تحسب المقاييس على **التدريب** (`train_`) وعلى **الجزء المخبّي** (`test_`).
3. تحسب الفرق `f1_gap_train_minus_test` (علامة الـ overfitting).
4. تسجّل كل ده في MLflow.

**الدالة `run_all_experiments`**: بتقسّم الداتا:
```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.VALID_SIZE,
                                          stratify=y, random_state=RS)
```
`stratify=y` يعني الجزئين فيهم نفس نسبة المغادرة. بعدها 7 مراحل (دوّر على `== Stage`):

| المرحلة | بتعمل إيه | الكود الأساسي |
|---|---|---|
| 1 baseline | بتدرّب الخمس موديلات بالإعدادات الافتراضية وتقارنهم | `for name in MODEL_SPECS:` ثم `fit_and_score(...)` |
| 2 imbalance | نفس الموديلات بـ `class_weight="balanced"` | `build_pipeline(name, class_weight="balanced")` |
| 3 overfitting | تغيّر عمق الشجرة وعدد جيران KNN وحجم الداتا | `for d in [1, 2, 3, ... None]` و`for k in [1, 3, 5, ...]` |
| 4 feature selection | تختار أفضل K عمود | `SelectKBest(f_classif, k=k)` |
| 5 PCA | تضغط الأعمدة وتحتفظ بـ 95% من المعلومات | `PCA(n_components=0.95)` |
| 6 tuning | تجرّب إعدادات Gradient Boosting | `RandomizedSearchCV(n_iter=12, cv=3, scoring="f1")` |
| 7 final | تختار الأحسن وتحفظه | `joblib.dump(final, ".../final_model.joblib")` |

**اختيار الموديل النهائي:** بنختار الأعلى F1 على الجزء المخبّي. ولو في تعادل (فرق أقل من 0.001) بنفضّل Gradient Boosting لأنه بيدّي احتمالات مرتّبة. وبعد الاختيار بنختبره على **الملف المنفصل** (`external_`) من غير ما يدخل في أي اختيار.

كمان في المرحلة 7: `permutation_importance` بتوريك أهم الأعمدة.

## 8) `src/tracking.py`: MLflow
الدالة `run(name, stage, params)` بتفتح "تجربة" في MLflow، وجواها:
- `mlflow.log_params(...)`: الإعدادات.
- `mlflow.log_metrics(...)`: النتائج.
- `mlflow.log_artifact(...)`: الرسومات.
- `_log_model(...)`: بيسجّل الموديل ويضيفه في الـ Registry باسم `churn-classifier`.

وبتحفظ كل حاجة كمان في `reports/runs_log.csv`.

## 9) ملفات تانية
- `predict.py`: بيحمّل الموديل ويدّي كل عميل احتمال مغادرة وفئة (High/Medium/Low).
- `azure/score.py`: سكريبت الـ endpoint (دالة `init` تحمّل الموديل، ودالة `run` ترد على كل طلب).
- `azure/deploy_azureml.py`: بينشر الموديل على Azure (لسه ما اتجرّبش).
- `log_final_model.py`: بيسجّل الموديل المحفوظ في MLflow من غير إعادة تدريب.

---

## سيناريو عرض الكود (3 دقائق)
1. افتح `run_all.py`: "ده الملف الرئيسي، بيشغّل الخطوات بالترتيب."
2. افتح `src/models.py`: "هنا الموديلات الخمسة، ومعاهم هل محتاجين scaling."
3. افتح `src/train.py` ودوّر على `Stage 1`: "هنا الحلقة اللي بتدرّب الخمس موديلات وتقارنهم، وبتنادي `fit_and_score` اللي بتحسب المقاييس وتسجّل في MLflow."
4. افتح `reports/figures/model_01_baseline_comparison.png`: "ودي نتيجة المقارنة."
5. افتح MLflow على الشاشة وورّيهم الجدول: "وده سجل كل التجارب."

## لو المدرّس سأل
- **"فين الـ overfitting؟"** ← `train.py`، المرحلة 3 (`Stage 3`)، والرسم `fit_01_tree_depth_curve.png`.
- **"فين الـ class imbalance؟"** ← المرحلة 2، ونسب الـ Churn في `EDA_Report.md`.
- **"فين الـ scaling والـ encoding؟"** ← `features.py`، الدالة `make_preprocessor`.
- **"فين الـ feature engineering؟"** ← `features.py`، الكلاس `FeatureEngineer`.
- **"إزاي بتتأكد من نتايجك؟"** ← الجزء المخبّي (`test_`) والملف المنفصل (`external_`).
- **"فين الموديل النهائي؟"** ← `models/final_model.joblib` وفي MLflow تبويب Models.
