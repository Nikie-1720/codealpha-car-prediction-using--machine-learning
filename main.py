# =====================================================================
# TASK 3: Car Price Prediction with Machine Learning
# =====================================================================
import pandas as pd, numpy as np, os, joblib, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
sns.set_theme(style="whitegrid")
OUT = "charts"; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# STEP 1: LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv("dataset/car data.csv")
print("Shape:", df.shape); print(df.head()); print(df.info())

# ---------------------------------------------------------------
# STEP 2: DATA CLEANING / PREPROCESSING
# ---------------------------------------------------------------
print("\nMissing values:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
for c in ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]:
    df[c] = df[c].str.strip()
print("\nStats:\n", df.describe().round(2))

# ---------------------------------------------------------------
# STEP 3: FEATURE ENGINEERING
# ---------------------------------------------------------------
CURRENT_YEAR = 2026
df["Car_Age"] = CURRENT_YEAR - df["Year"]            # age is more meaningful than year
df["Brand"] = df["Car_Name"].str.split().str[0].str.lower()   # "brand goodwill" proxy
df["Brand"] = df["Brand"].replace({"land": "land rover"})
# Brand goodwill: average market value level of the brand (Present_Price) - computed on TRAIN only (see step 5)
print("\nBrands:", df["Brand"].nunique(), "| Top:", df["Brand"].value_counts().head(8).to_dict())

# ---------------------------------------------------------------
# STEP 4: EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
sns.histplot(df.Selling_Price, kde=True, ax=ax[0, 0], color="#2a6f97"); ax[0, 0].set_title("Selling Price distribution (lakhs)")
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price", hue="Fuel_Type", ax=ax[0, 1]); ax[0, 1].set_title("Present vs Selling price")
sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price", ax=ax[0, 2], hue="Fuel_Type", legend=False); ax[0, 2].set_title("Price by Fuel Type")
sns.boxplot(data=df, x="Transmission", y="Selling_Price", ax=ax[1, 0], hue="Transmission", legend=False); ax[1, 0].set_title("Price by Transmission")
sns.scatterplot(data=df, x="Driven_kms", y="Selling_Price", ax=ax[1, 1], color="#e76f51"); ax[1, 1].set_title("Mileage vs Price")
sns.boxplot(data=df, x="Car_Age", y="Selling_Price", ax=ax[1, 2], color="#2a9d8f"); ax[1, 2].set_title("Price by Car Age")
plt.tight_layout(); plt.savefig(f"{OUT}/01_eda.png", dpi=150); plt.close()

plt.figure(figsize=(7, 5))
sns.heatmap(df[["Selling_Price", "Present_Price", "Driven_kms", "Car_Age", "Owner"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation heatmap"); plt.tight_layout(); plt.savefig(f"{OUT}/02_correlation.png", dpi=150); plt.close()
print("\nCorrelation with Selling_Price:\n",
      df[["Selling_Price", "Present_Price", "Driven_kms", "Car_Age", "Owner"]].corr()["Selling_Price"].round(2))

# ---------------------------------------------------------------
# STEP 5: TRAIN / TEST SPLIT + PIPELINE
# ---------------------------------------------------------------
X = df.drop(columns=["Selling_Price", "Car_Name", "Year"])
y = df["Selling_Price"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# Brand goodwill (target-free): mean Present_Price per brand, learned from training data only
brand_goodwill = X_tr.groupby("Brand")["Present_Price"].mean()
global_mean = X_tr["Present_Price"].mean()
for d in (X_tr, X_te):
    d["Brand_Goodwill"] = d["Brand"].map(brand_goodwill).fillna(global_mean)
X_tr = X_tr.drop(columns="Brand"); X_te = X_te.drop(columns="Brand")

num = ["Present_Price", "Driven_kms", "Car_Age", "Owner", "Brand_Goodwill"]
cat = ["Fuel_Type", "Selling_type", "Transmission"]
pre = ColumnTransformer([("num", StandardScaler(), num),
                         ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)])

# ---------------------------------------------------------------
# STEP 6: TRAIN & COMPARE REGRESSION MODELS
# ---------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42),
}
rows, fitted = [], {}
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("model", m)]).fit(X_tr, y_tr)
    p = pipe.predict(X_te)
    cv = cross_val_score(Pipeline([("pre", pre), ("model", m)]), X_tr, y_tr, cv=5, scoring="r2").mean()
    rows.append({"Model": name, "R2_test": r2_score(y_te, p), "R2_CV(5-fold)": cv,
                 "MAE": mean_absolute_error(y_te, p), "RMSE": np.sqrt(mean_squared_error(y_te, p))})
    fitted[name] = pipe
# Model selection uses 5-fold CV R2 (more stable than one 60-row test split on a small dataset with outliers)
res = pd.DataFrame(rows).sort_values("R2_CV(5-fold)", ascending=False).round(3)
print("\n=== MODEL COMPARISON ===\n", res.to_string(index=False))
res.to_csv("model_comparison.csv", index=False)

# ---------------------------------------------------------------
# STEP 7: EVALUATE BEST MODEL
# ---------------------------------------------------------------
best_name = res.iloc[0]["Model"]; best = fitted[best_name]
pred = best.predict(X_te)
print(f"\nBest model: {best_name}  R2={r2_score(y_te, pred):.3f}  MAE={mean_absolute_error(y_te, pred):.3f} lakhs")

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(y_te, pred, alpha=.7, color="#2a6f97"); lim = [0, max(y_te.max(), pred.max()) + 1]
ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Actual price"); ax[0].set_ylabel("Predicted price")
ax[0].set_title(f"Actual vs Predicted ({best_name})")
ax[1].scatter(pred, y_te - pred, alpha=.7, color="#e76f51"); ax[1].axhline(0, color="k")
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Residual"); ax[1].set_title("Residual plot")
plt.tight_layout(); plt.savefig(f"{OUT}/03_actual_vs_predicted.png", dpi=150); plt.close()

plt.figure(figsize=(8, 4)); res.set_index("Model")["R2_test"].sort_values().plot(kind="barh", color="#2a9d8f")
plt.title("Model comparison (R² on test set)"); plt.tight_layout(); plt.savefig(f"{OUT}/04_model_comparison.png", dpi=150); plt.close()

# Feature importance
rf = fitted["Random Forest"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values()
imp.plot(kind="barh", figsize=(8, 5), color="#264653"); plt.title("Feature importance (Random Forest)")
plt.tight_layout(); plt.savefig(f"{OUT}/05_feature_importance.png", dpi=150); plt.close()
print("\nFeature importance:\n", imp.sort_values(ascending=False).round(3))

# ---------------------------------------------------------------
# STEP 8: SAVE MODEL + SAMPLE PREDICTION
# ---------------------------------------------------------------
joblib.dump({"model": best, "brand_goodwill": brand_goodwill, "global_mean": global_mean}, "car_price_model.joblib")
sample = pd.DataFrame([{"Present_Price": 9.5, "Driven_kms": 40000, "Car_Age": 8, "Owner": 0,
                        "Brand_Goodwill": brand_goodwill.get("city", global_mean),
                        "Fuel_Type": "Petrol", "Selling_type": "Dealer", "Transmission": "Manual"}])
print(f"\nSample prediction (9.5L present price, 8 yrs old, 40k km, Petrol, Manual): {best.predict(sample)[0]:.2f} lakhs")
