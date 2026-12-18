# %% [markdown]
# # Predicting Regional Birth Declines in the Philippines
# Classification of next-year birth decline (7 models), following the class template.
# Data: PSA OpenSTAT registered live births by legitimacy status and region, 2020-2024.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, auc, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)

YEARS = [2020, 2021, 2022, 2023, 2024]

# %% [markdown]
# ## 1. Dataset (cleaned PSA table, 15 regions with consistent 2020-2024 series)
# Negros Island Region, Western Visayas and Central Visayas are left out of modeling
# because Negros Island Region only exists in 2024. Each tuple is (Total births, Marital births).

# %%
DATA = {
    'NCR': ([198981, 160946, 160132, 164002, 152638], [62953, 49650, 48309, 51315, 46683]),
    'CAR': ([26239, 23701, 24820, 25447, 23760], [14477, 13198, 13443, 13881, 12358]),
    'Ilocos Region': ([70617, 62597, 63240, 67988, 63424], [32899, 28429, 28154, 30581, 26768]),
    'Cagayan Valley': ([49956, 45648, 48798, 48749, 44359], [27578, 24971, 26242, 25782, 22762]),
    'Central Luzon': ([179603, 159984, 170318, 166344, 155148], [76941, 67110, 69199, 68444, 61581]),
    'CALABARZON': ([232606, 204333, 216792, 217906, 205232], [89495, 76505, 78054, 80094, 72421]),
    'MIMAROPA Region': ([42759, 38371, 41158, 43467, 40868], [20263, 17858, 18592, 19668, 17089]),
    'Bicol Region': ([96627, 87464, 96962, 97716, 90033], [40121, 36198, 39021, 38573, 33690]),
    'Eastern Visayas': ([59251, 56105, 62753, 60003, 56614], [19584, 18155, 19066, 17797, 16207]),
    'Zamboanga Peninsula': ([51866, 49684, 56407, 55313, 54952], [27636, 26293, 28716, 27767, 28700]),
    'Northern Mindanao': ([81001, 75441, 79433, 79551, 72880], [34307, 32320, 32946, 32710, 28779]),
    'Davao Region': ([77716, 69868, 75087, 73622, 68290], [30564, 27938, 29276, 28252, 25231]),
    'SOCCSKSARGEN': ([73075, 66677, 70224, 69223, 65259], [41831, 37893, 39816, 38003, 34491]),
    'Caraga': ([39174, 36108, 39986, 38474, 35447], [16069, 14272, 15577, 15225, 13172]),
    'BARMM': ([28518, 32495, 40035, 36066, 37267], [26971, 30816, 38129, 34152, 34723]),
}

rows = []
for region, (total, marital) in DATA.items():
    for y, t, m in zip(YEARS, total, marital):
        rows.append([region, y, t, m, t - m])
births = pd.DataFrame(rows, columns=['Region', 'Year', 'Total', 'Marital', 'NonMarital'])
assert (births.Total == births.Marital + births.NonMarital).all()
print(births.shape)
births.head(10)

# %% [markdown]
# ## 2. Exploratory charts

# %%
nat = births.groupby('Year')[['Total', 'Marital', 'NonMarital']].sum()
nat.plot(marker='o', figsize=(9, 5))
plt.title('Births in the 15 modeled regions, 2020-2024', fontsize=14, fontweight='bold')
plt.ylabel('Registered live births'); plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout(); plt.show()

b24 = births[births.Year == 2024].sort_values('Total')
plt.figure(figsize=(9, 6))
sns.barplot(data=b24, y='Region', x='Total', color='#1f5fa8')
plt.title('Registered live births by region, 2024', fontsize=14, fontweight='bold')
plt.xlabel('Births'); plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Data transformation: momentum features and target
# Target = 1 if the region's births DECLINE in the next year, else 0.
# Rows: 15 regions x 3 years (2021, 2022, 2023) = 45.

# %%
feat = []
for region, g in births.groupby('Region'):
    g = g.sort_values('Year').reset_index(drop=True)
    g['Share'] = g.NonMarital / g.Total
    for i in range(1, 4):                      # years 2021..2023
        cur, prev, nxt = g.loc[i], g.loc[i - 1], g.loc[i + 1]
        peak = g.loc[:i, 'Total'].max()
        feat.append({
            'Region': region, 'Year': int(cur.Year),
            'GrowthTotal': cur.Total / prev.Total - 1,
            'GrowthMarital': cur.Marital / prev.Marital - 1,
            'GrowthNonMarital': cur.NonMarital / prev.NonMarital - 1,
            'ShareChange': cur.Share - prev.Share,
            'DistFromPeak': (peak - cur.Total) / peak,
            'NonMaritalShare': cur.Share,
            'Target': int(nxt.Total < cur.Total),
        })
df = pd.DataFrame(feat)
FEATURES = ['GrowthTotal', 'GrowthMarital', 'GrowthNonMarital', 'ShareChange',
            'DistFromPeak', 'Year', 'NonMaritalShare']
print(df.shape, '| declines:', df.Target.sum(), '| increases:', (1 - df.Target).sum(),
      '| majority baseline: %.1f%%' % (100 * max(df.Target.mean(), 1 - df.Target.mean())))
df.head()

# %% [markdown]
# ## 3b. Scatter plots of the features

# %%
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x='GrowthTotal', y='DistFromPeak', hue=df['Target'].map({0: 'Increase next year', 1: 'Decline next year'}),
                palette={'Increase next year': '#1f5fa8', 'Decline next year': 'coral'}, alpha=0.8, edgecolor='w', s=70)
plt.axvline(0, color='gray', linestyle='--', lw=1)
plt.title('Previous-year growth vs distance from peak', fontsize=14, fontweight='bold')
plt.xlabel('Previous-year growth in total births'); plt.ylabel('Distance from peak (share below past maximum)')
plt.grid(True, linestyle='--', alpha=0.5); plt.legend(title='Outcome'); plt.tight_layout(); plt.show()

plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x='NonMaritalShare', y='GrowthTotal', hue=df['Target'].map({0: 'Increase next year', 1: 'Decline next year'}),
                palette={'Increase next year': '#1f5fa8', 'Decline next year': 'coral'}, alpha=0.8, edgecolor='w', s=70)
plt.title('Non-marital share vs previous-year growth', fontsize=14, fontweight='bold')
plt.xlabel('Non-marital share of births'); plt.ylabel('Previous-year growth in total births')
plt.grid(True, linestyle='--', alpha=0.5); plt.legend(title='Outcome'); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Train / test split
# `USE_PAPER_TEST_ROWS = True` uses the same 9 test rows shown in the project dashboard.
# Set it to False for a stratified 80/20 split with random_state=42 (as in the class example).

# %%
USE_PAPER_TEST_ROWS = True
PAPER_TEST = {('SOCCSKSARGEN', 2023), ('Caraga', 2021), ('Zamboanga Peninsula', 2021),
              ('MIMAROPA Region', 2022), ('NCR', 2023), ('Caraga', 2022), ('NCR', 2021),
              ('Eastern Visayas', 2022), ('Central Luzon', 2021)}

X, y = df[FEATURES], df['Target']
if USE_PAPER_TEST_ROWS:
    is_test = df.apply(lambda r: (r.Region, r.Year) in PAPER_TEST, axis=1)
    X_train, X_test, y_train, y_test = X[~is_test], X[is_test], y[~is_test], y[is_test]
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
print('train', X_train.shape, 'test', X_test.shape)

# %% [markdown]
# ## 5. Train the seven classifiers

# %%
models = {
    'Gaussian Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42),
    'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    'SVM (RBF)': make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, random_state=42)),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42),
}
preds, probs, results = {}, {}, []
for name, m in models.items():
    m.fit(X_train, y_train)
    preds[name] = m.predict(X_test)
    probs[name] = (m.predict_proba(X_test)[:, 1] if hasattr(m, 'predict_proba')
                   else m.decision_function(X_test))
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, preds[name]),
        'Precision': precision_score(y_test, preds[name], zero_division=0),
        'Recall': recall_score(y_test, preds[name], zero_division=0),
        'F1-Score': f1_score(y_test, preds[name], zero_division=0),
        'ROC AUC': roc_auc_score(y_test, probs[name]),
    })
comparison_df = pd.DataFrame(results).set_index('Model')
print('=== Model Performance Comparison (test set) ===')
display(comparison_df.style.format('{:.4f}').background_gradient(cmap='Blues', axis=0))

# %% [markdown]
# ## 6. Cross-validated accuracy (more reliable than one 9-row split)

# %%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=42)
cv_rows = []
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, scoring='accuracy')
    cv_rows.append({'Model': name, 'CV accuracy (%)': 100 * s.mean(), 'Std': 100 * s.std()})
cv_df = pd.DataFrame(cv_rows).set_index('Model').sort_values('CV accuracy (%)', ascending=False)
display(cv_df.style.format('{:.1f}'))

# %% [markdown]
# ## 6b. Harsher check: hold out a whole year
# Train on two years, test on the third, for each of 2021, 2022 and 2023 (pooled accuracy over all 45 rows).

# %%
yr_rows = []
for name, m in models.items():
    correct = 0
    for yr in [2021, 2022, 2023]:
        tr, te = df.Year != yr, df.Year == yr
        m.fit(X[tr], y[tr])
        correct += (m.predict(X[te]) == y[te]).sum()
    yr_rows.append({'Model': name, 'Held-out-year accuracy (%)': 100 * correct / len(df)})
yr_df = pd.DataFrame(yr_rows).set_index('Model')
display(yr_df.style.format('{:.1f}'))

# %% [markdown]
# ## 7. Confusion matrices and ROC curves

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, p, labels=[0, 1]),
                           display_labels=['Increase', 'Decline']).plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.set_title(name)
axes.ravel()[-1].axis('off')
plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 6))
for name, pr in probs.items():
    fpr, tpr, _ = roc_curve(y_test, pr)
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=9); plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# %% [markdown]
# ## 8. 2025 forecast: vote of the seven models
# Each model is refit on all 45 rows and predicts using each region's 2024 momentum.

# %%
f25 = []
for region, g in births.groupby('Region'):
    g = g.sort_values('Year').reset_index(drop=True)
    g['Share'] = g.NonMarital / g.Total
    cur, prev, peak = g.loc[4], g.loc[3], g.Total.max()
    f25.append({'Region': region, 'Year': 2024,
                'GrowthTotal': cur.Total / prev.Total - 1,
                'GrowthMarital': cur.Marital / prev.Marital - 1,
                'GrowthNonMarital': cur.NonMarital / prev.NonMarital - 1,
                'ShareChange': cur.Share - prev.Share,
                'DistFromPeak': (peak - cur.Total) / peak,
                'NonMaritalShare': cur.Share})
F = pd.DataFrame(f25).set_index('Region')
votes = pd.DataFrame({name: m.fit(X, y).predict(F[FEATURES]) for name, m in models.items()}, index=F.index)
forecast = pd.DataFrame({'Decline votes (of 7)': votes.sum(axis=1)})
forecast['Consensus %'] = (100 * forecast.iloc[:, 0] / 7).round(0)
forecast['Flag (>=6 votes)'] = np.where(forecast.iloc[:, 0] >= 6, 'Likely decline', '')
display(forecast.sort_values('Decline votes (of 7)', ascending=False))
