# Data-Driven Survival Intelligence: Titanic Dataset Analysis

## Executive Summary
This report presents actionable insights and survival pattern analysis from the historical Titanic disaster dataset. Using foundational data manipulation techniques (Python Lists, NumPy, Pandas) without relying on automated Machine Learning (AutoML) or direct ML libraries, we have engineered meaningful features and developed a highly interpretable, manual predictive scoring model that achieves **77.55% accuracy** on the training data.

---

## 1. Feature Engineering Logic
Raw data rarely tells the full story. To improve the predictive power and interpretability of our model, several new features were engineered from the base dataset:

### Missing Value Imputation
*   **Age:** Missing age values (approx. 20% of the dataset) were imputed using the median age. The median is robust against outliers, ensuring the overall distribution isn't heavily skewed.
*   **Embarked:** Missing embarkation ports were filled with the mode ('S' - Southampton), which was the most common port of departure.
*   **Cabin:** The `Cabin` column was dropped entirely due to extreme sparsity (over 77% missing data), making it unreliable for baseline modeling.

### Engineered Features
1.  **FamilySize:** Created by combining `SibSp` (siblings/spouses) and `Parch` (parents/children) plus the passenger themselves (+1). This helps identify if large families faced distinct survival challenges compared to smaller families or solo travelers.
2.  **IsAlone:** A binary flag derived from `FamilySize`. Passengers with `FamilySize == 1` are marked as traveling alone (`IsAlone = 1`). Solo travelers often exhibit different behavioral patterns during crises.
3.  **Title Extracting & Consolidation:** Extracted socio-economic or professional titles (e.g., Mr., Mrs., Master., Dr.) from the `Name` column. Rare titles were consolidated under a `Rare` category, while synonymous titles (Mlle/Ms -> Miss, Mme -> Mrs) were grouped. This captures social status and gender nuances more effectively than raw text.
4.  **Sex_Code:** The `Sex` string column was mapped to binary numerical values (0 for Male, 1 for Female) to facilitate rapid, vectorized mathematical operations in NumPy.

---

## 2. Actionable Insights & Business Interpretation
Analyzing the engineered dataset reveals stark survival priorities that prioritized certain demographics during the evacuation:

*   **The "Women and Children First" Policy was Strictly Enforced:** Gender and Age are the strongest predictors of survival. Adult females have a vastly higher survival rate compared to adult males across all passenger classes. Children (under the age of 15) also demonstrated high survival rates, reflecting priority boarding on lifeboats.
*   **Socio-Economic Status (Passenger Class) is a Critical Determinant:** First-class passengers survived at a significantly higher rate than those in second or third class. The intersection of class and gender is particularly lethal: adult males in the 3rd class had the lowest probability of survival among all demographic segments.
*   **Family Structure Dynamics:** Traveling alone or in very large families slightly decreased survival odds compared to traveling in small families (1-3 relatives). Large families likely struggled to coordinate and stay together during the chaos, while single travelers lacked an immediate support network.

---

## 3. Manual Predictive Logic (White-Box Model)
To demonstrate minimal black-box modeling, a manual scoring rule was implemented using vectorized NumPy arrays based purely on the derived business insights.

The logic operates on three primary rules:
1.  **High Priority (Rule 1a):** All females in 1st and 2nd class are predicted to **survive**.
2.  **Child Priority (Rule 1b):** All children (Age < 15), regardless of sex or class, are predicted to **survive**.
3.  **Nuanced Priority (Rule 1c):** Females in 3rd class who are *not* traveling alone (have family support) are predicted to **survive**.
4.  **Default (Baseline):** All other passengers (primarily adult males and solo 3rd class females) are predicted to perish.

### Logic Evaluation
*   **Total Passengers Evaluated:** 891
*   **Correct Predictions:** 691
*   **Baseline Accuracy:** **77.55%**

This transparent, rule-based approach proves that significant predictive power can be achieved simply by understanding core business logic and behavioral patterns within the data, without relying on complex, opaque machine learning algorithms.
