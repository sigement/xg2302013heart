"""
课程设计：基于机器学习的心力衰竭预测与影响因素挖掘研究
运行方式：
    pip install -r requirements.txt
    python src/heart_failure_prediction_analysis.py
说明：脚本默认读取 data 目录下两份 CSV，输出结果到 results 和 figures 目录。
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
FIGURE_DIR = BASE_DIR / "figures"
RESULT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

# 中文字体设置：Windows 可改为 SimHei；Linux 环境使用 Noto Sans CJK。
for fp in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = "Noto Sans CJK JP" if "NotoSans" in fp else "SimHei"
        break
plt.rcParams["axes.unicode_minus"] = False


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(df: pd.DataFrame, target: str):
    X = df.drop(columns=[target])
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_ohe())
        ]), cat_cols)
    ], verbose_feature_names_out=False)
    return preprocessor, num_cols, cat_cols


def get_feature_names(preprocessor, num_cols, cat_cols):
    names = list(num_cols)
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        names += list(ohe.get_feature_names_out(cat_cols))
    return names


def run_models(df: pd.DataFrame, target: str, dataset_name: str):
    X, y = df.drop(columns=[target]), df[target]
    preprocessor, num_cols, cat_cols = build_preprocessor(df, target)
    models = {
        "逻辑回归": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "决策树": DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=42),
        "随机森林": RandomForestClassifier(n_estimators=120, min_samples_leaf=3, class_weight="balanced", random_state=42),
        "梯度提升树": GradientBoostingClassifier(n_estimators=80, random_state=42),
        "SVM-RBF": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    rows, fitted = [], {}

    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        cvres = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "数据集": dataset_name,
            "模型": name,
            "CV准确率": cvres["test_accuracy"].mean(),
            "CV精确率": cvres["test_precision"].mean(),
            "CV召回率": cvres["test_recall"].mean(),
            "CV-F1": cvres["test_f1"].mean(),
            "CV-AUC": cvres["test_roc_auc"].mean(),
            "测试准确率": accuracy_score(y_test, pred),
            "测试精确率": precision_score(y_test, pred, zero_division=0),
            "测试召回率": recall_score(y_test, pred, zero_division=0),
            "测试F1": f1_score(y_test, pred, zero_division=0),
            "测试AUC": roc_auc_score(y_test, prob),
        })
        fitted[name] = pipe

    result = pd.DataFrame(rows).sort_values(["CV-AUC", "CV-F1"], ascending=False)
    best_name = result.iloc[0]["模型"]
    best = fitted[best_name]
    feature_names = get_feature_names(best.named_steps["preprocess"], num_cols, cat_cols)
    model = best.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"特征": feature_names, "重要性": model.feature_importances_}).sort_values("重要性", ascending=False)
    else:
        importance = pd.DataFrame({"特征": feature_names, "重要性": np.nan})
    cm = confusion_matrix(y_test, best.predict(X_test))
    return result, importance, cm, best_name


def barh_importance(df: pd.DataFrame, title: str, path: Path, rename=None):
    top = df.head(8).iloc[::-1]
    labels = [rename.get(x, x) if rename else x for x in top["特征"]]
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=200)
    ax.barh(np.arange(len(top)), top["重要性"])
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("重要性")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(top["重要性"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()


def main():
    clinical = pd.read_csv(DATA_DIR / "heart_failure_clinical_records_dataset.csv")
    heart = pd.read_csv(DATA_DIR / "heart_disease_prediction.csv")
    clinical_res, clinical_fi, clinical_cm, clinical_best = run_models(clinical, "DEATH_EVENT", "心衰临床记录数据集")
    heart_res, heart_fi, heart_cm, heart_best = run_models(heart, "HeartDisease", "心脏病预测数据集")
    metrics = pd.concat([clinical_res, heart_res], ignore_index=True)
    metrics.to_csv(RESULT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
    clinical_fi.to_csv(RESULT_DIR / "clinical_feature_importance.csv", index=False, encoding="utf-8-sig")
    heart_fi.to_csv(RESULT_DIR / "heart_feature_importance.csv", index=False, encoding="utf-8-sig")
    np.savetxt(RESULT_DIR / "clinical_confusion_matrix.csv", clinical_cm, delimiter=",", fmt="%d")
    np.savetxt(RESULT_DIR / "heart_confusion_matrix.csv", heart_cm, delimiter=",", fmt="%d")

    rename = {"time":"随访时间", "serum_creatinine":"血清肌酐", "ejection_fraction":"射血分数", "age":"年龄", "platelets":"血小板", "creatinine_phosphokinase":"肌酸磷酸激酶", "serum_sodium":"血清钠", "smoking":"吸烟"}
    barh_importance(clinical_fi, "随机森林特征重要性（临床数据集）", FIGURE_DIR / "clinical_feature_importance.png", rename)
    barh_importance(heart_fi, "补充数据集：心脏病预测关键变量", FIGURE_DIR / "heart_feature_importance.png")
    print(metrics.round(3))
    print(f"主数据集最佳模型：{clinical_best}；补充数据集最佳模型：{heart_best}")

if __name__ == "__main__":
    main()
