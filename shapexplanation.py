import json
import os
import joblib
from data_preparation import data_preparation
from train_model import prepare_inputs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import shap
from lime.lime_tabular import LimeTabularExplainer

Result_Dir = "data/results/"
SHAP_DIR = os.path.join(Result_Dir, "explain")
TOP =10
Target_features = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
os.environ.setdefault("USE_CACHE", "1")


def load_alldata():
    df_train,df_validation,df_forecast = data_preparation()
    with open("models/classical_features.json",encoding="utf-8")as f:
        featuresList = json.load(f)
    x_train = prepare_inputs(df_train)[featuresList]
    x_validation = prepare_inputs(df_validation)[featuresList]
    x_latest= prepare_inputs(df_forecast)[featuresList]
    x_latest = x_latest.dropna()

    if len(x_latest)>0:
        newTimestamps=df_forecast.loc[x_latest.index,"timestamp"]
    else:
        newTimestamps=None
    models ={}
    for target in Target_features:
        file_path = f"models/{target}_random_forest.joblib"
        if os.path.exists(file_path):
            models[target]=joblib.load(file_path)
        else:
            print(f"Missing model for {target},skipped")
    return featuresList,x_train,x_validation,x_latest,newTimestamps,models

def shapForTarget(target,wrapped_model,x_validation,features):
    model = wrapped_model.estimator_
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_validation)
    shap_values = np.asarray(shap_values)
    shap.summary_plot(shap_values,x_validation,feature_names=features,show=False,max_display=12)
    plt.gcf().suptitle( f"{target}: What affects the 24-hour forecast?",y=1.02)
    plt.savefig(os.path.join(SHAP_DIR, f"shap_{target}.png"),bbox_inches="tight",dpi=130)
    shap_importance = pd.Series(np.abs(shap_values).mean(axis=0),index=features).sort_values(ascending=False)
    model_importance = pd.Series(model.feature_importances_,index=features)

    return shap_importance, model_importance


def lime_for_target(target, wrapped,x_train, features, X_new, new_ts):
    model = wrapped.estimator_
    explainer = LimeTabularExplainer(x_train.to_numpy(),feature_names=features,mode="regression",random_state=42)
    row = X_new.iloc[[-1]]

    explainPrediction = explainer.explain_instance(row.to_numpy()[0],lambda data: model.predict(pd.DataFrame(data, columns=features)),num_features=TOP)
    currentValue = float(row[target].iloc[0])
    predictedValue = float(wrapped.predict(row)[0])
    fig = explainPrediction.as_pyplot_figure()
    fig.suptitle(f"{target} at {pd.Timestamp(new_ts.iloc[-1]):%Y-%m-%d %H:%M} UTC: "f"now {currentValue:.2f} -> forecast {predictedValue:.2f}")

    fig.savefig(os.path.join(SHAP_DIR, f"lime_{target}.png"),bbox_inches="tight",dpi=130)
    plt.close(fig)
    results = []
    for feature, weight in explainPrediction.as_list():
        results.append({"feature": target,"metric": feature,"weight": weight,"current": currentValue,"forecast": predictedValue})

    return results

def registered_winners():

    path = os.path.join(Result_Dir, "best_models.csv")

    if os.path.exists(path):
        df = pd.read_csv(path)
        return dict(zip(df["feature"], df["model"]))

    return {}

def main():
    os.makedirs(SHAP_DIR, exist_ok=True)
    features, X_train, X_val, X_new, new_ts, models = load_alldata()
    best_models = registered_winners()
    importance_rows = []
    agreement_rows = []
    lime_rows = []
    notes = []
    for target, wrapped in models.items():

        print(f"{target}: SHAP...", end=" ")
        mean_abs, builtin = shapForTarget(target, wrapped, X_val, features)
        total = mean_abs.sum()

        if total == 0:
            total = 1.0
        for rank, (feature, value) in enumerate(mean_abs.head(TOP).items(), start=1):
            importance_rows.append({
                "target": target,
                "rank": rank,
                "feature": feature,
                "mean_abs_shap": value,
                "share": value / total
            })
        rho = mean_abs.corr(builtin.reindex(mean_abs.index),method="spearman")
        shap_top3 = set(mean_abs.head(3).index)

        builtin_top3 = set(builtin.sort_values(ascending=False).head(3).index)
        top3_overlap = len(shap_top3 & builtin_top3)
        agreement_rows.append({"target": target,"spearman_with_builtin": rho,"top3_overlap": top3_overlap})
        
        if len(X_new) > 0:
            print("LIME...", end=" ")
            try:
                lime_results = lime_for_target(target, wrapped, X_train, features, X_new, new_ts)
                lime_rows.extend(lime_results)
            except Exception as error:
                print(f"LIME error: {error}", end=" ")

        print("done")
        top_features = mean_abs.head(3)

        top_text = ", ".join(
            f"{feature} ({value / total:.0%})"
            for feature, value in top_features.items()
        )
        proxy = ""
        if best_models.get(target, "random_forest") != "random_forest":

            proxy = (
                f" The best model is {best_models[target]}, "
                "but this explanation uses Random Forest."
            )

        if pd.isna(rho):
            rho_text = "not available"
        else:
            rho_text = f"{rho:.2f}"
        notes.append(
            f"- **{target}**: The main important features are {top_text}. "
            f"Agreement with built-in importance: {rho_text}.{proxy}"
        )

    pd.DataFrame(importance_rows).to_csv(os.path.join(SHAP_DIR, "shap_importance.csv"),index=False)

    pd.DataFrame(agreement_rows).to_csv(os.path.join(SHAP_DIR, "explain_agreement.csv"),index=False)

    pd.DataFrame(lime_rows).to_csv(os.path.join(SHAP_DIR, "lime_latest.csv"),index=False)

    caveats = [
        "",
        "**Limitations:**",
        "- The training dataset contains about 1,100 rows.",
        "- Some features are correlated with each other.",
        "- SHAP and LIME explain model predictions, not actual weather causes.",
        "- The models predict changes from the current value."
    ]
    with open(os.path.join(SHAP_DIR, "explain_notes.md"),"w",encoding="utf-8") as file:
        file.write(
            "# Model explanations\n\n"
            + "\n".join(notes + caveats)
            + "\n"
        )

    print(f"\nResults saved in {SHAP_DIR}")


if __name__ == "__main__":
    main()
