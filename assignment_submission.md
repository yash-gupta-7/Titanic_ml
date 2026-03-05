# Data-Driven Survival Intelligence: Titanic Assignment Submission

## Overview
This document contains the answers, insights, and screenshots of the code implemented to analyze the Titanic dataset without the use of direct Machine Learning libraries and AutoML, using Python Lists, NumPy, and Pandas.

## Part 1: Raw Data Exploration
The `Age` column was extracted into a standard Python list from the `train.csv` file without using Pandas.

### Code Screenshot (Part 1)
![Part 1 Code Screenshot](part1.png)

## Part 2: Data Cleaning & Feature Engineering
Using Pandas, missing values were imputed (median for `Age`, mode for `Embarked`), the `Cabin` column was dropped, and new features like `FamilySize`, `IsAlone`, and `Title` were extracted from existing columns.

### Code Screenshot (Part 2)
![Part 2 Code Screenshot](part2.png)

## Part 3: Final Predictive Logic
A structured scoring rule was implemented using pure NumPy arrays for vectorized operations. 
The rule assigns survival predictions primarily based on:
1. All females in 1st and 2nd class survive.
2. All children (Age < 15) survive.
3. Females in 3rd class who are not alone survive.
4. Default is perished.

The code evaluates to a strict accuracy comparing to the actual `Survived` values.

### Code Screenshot (Part 3)
![Part 3 Code Screenshot](part3.png)


## Business Insight Report

### 1. Feature Engineering Logic
Raw data rarely tells the full story. To improve the predictive power and interpretability of our model, several new features were engineered from the base dataset:

*   **Age Imputation:** Missing age values (approx. 20%) were imputed using the median age. The median is robust against outliers.
*   **FamilySize & IsAlone:** Explored whether grouped families survived at different rates compared to individual travelers.
*   **Title Extracting:** Extracted socio-economic titles (e.g., Mr., Mrs., Master., Dr.) from the `Name` column to capture social status.

### 2. Actionable Insights
*   **"Women and Children First":** Gender and Age are the strongest predictors of survival. Adult females have a vastly higher survival rate compared to adult males across all passenger classes. Children demonstrated high survival rates.
*   **Socio-Economic Status:** First-class passengers survived at a significantly higher rate than those in second or third class. Adult males in the 3rd class had the lowest probability of survival.
*   **Family Structure Dynamics:** Traveling alone or in very large families slightly decreased survival odds compared to traveling in small families (1-3 relatives). 

### 3. Logic Evaluation Results
*   **Baseline Accuracy:** **77.55%**
This transparent approach proves that considerable predictive power can be achieved simply with logic and insights, reaching an accuracy close to 80% without opaque algorithms.
