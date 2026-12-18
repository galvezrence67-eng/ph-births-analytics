# Predicting Regional Birth Declines in the Philippines

Descriptive and predictive analytics of registered live births in the Philippines, 2020–2024, by legitimacy status and mother's region of residence. Course project for ISEL102 / Data Mining, BSIS 3B, State University of Northern Negros.

**Author:** John Clarence Galvez (galvezrence67@gmail.com)

## Project URL
- **Live dashboard:** https://galvezrence67-eng.github.io/ph-births-analytics/  *(works after GitHub Pages is enabled; see below)*
- **Repository:** https://github.com/galvezrence67-eng/ph-births-analytics

## What is inside
| Folder | Contents |
|---|---|
| `data/` | `births_by_region_year.csv`: cleaned PSA table (18 regions, 2020–2024). Original PSA download is in `data/raw/`. |
| `notebooks/` | `Births_Classification.ipynb`: seven classifiers (Gaussian Naive Bayes, Decision Tree, Logistic Regression, Random Forest, KNN, SVM, Gradient Boosting), repeated CV, held-out-year check, confusion matrices, ROC curves, 2025 vote. Open in Google Colab. |
| `clustering/` | `regions_features.arff` / `.csv`: input used for clustering in WEKA 3.8.7 (SimpleKMeans, Ward, EM, DBSCAN). |
| `docs/` | Web dashboard (HTML + Chart.js 4.4.1): Overview, Explore, Data, Regions, Predictive Models, Clusters, 2025 Forecast. |
| `paper/` | IMRAD manuscript (`.docx` and `.pdf`). |

## Dataset
Philippine Statistics Authority, OpenSTAT. *Number of Registered Live Births by Legitimacy Status and Sex of the Child, and by Usual Residence of Mother, Philippines* (OpenSTAT table, 2020–2024). https://openstat.psa.gov.ph. Data come from civil registration and are not adjusted for under-registration.

## How to run
**Notebook:** open `notebooks/Births_Classification.ipynb` in Google Colab, then Runtime > Run all. The data are built into the notebook.

**Dashboard (online):** open the live URL above.

**Dashboard (XAMPP):** copy the contents of `docs/` into `C:\xampp\htdocs\births_dashboard\`, start Apache, and open http://localhost/births_dashboard/ . It works offline.

**Clustering in WEKA:** open `clustering/regions_features.arff`, apply the Standardize filter, then run SimpleKMeans with k = 3.

## Method summary
- Cleaned the PSA table (title rows and blank row removed, region names standardized, missing cells flagged, totals verified).
- 15 regions with consistent series give 45 region-year rows; target = births decline the next year (baseline 51.1%).
- Features: previous-year growth (total, marital, non-marital), non-marital share change, distance from peak, year, non-marital share.
- Clustering (WEKA 3.8.7, k = 3): large Luzon regions (NCR, Central Luzon, CALABARZON), 11 mid-sized regions, and BARMM as a growth outlier.

## Limitations
Only about 45 modeling rows and three years of history, so results are indicative, not a validated forecast. Negros Island Region appears only in 2024, so three regions were left out of modeling.
