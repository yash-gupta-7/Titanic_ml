import pandas as pd
import numpy as np
import re

def clean_and_engineer(filepath, output_filepath):
    print(f"Loading data from {filepath} using Pandas...")
    df = pd.read_csv(filepath)
    
    # 1. Handling Missing Values
    print("\nHandling missing values...")
    # Age: Impute missing values with the median age
    median_age = df['Age'].median()
    df.fillna({'Age': median_age}, inplace=True)
    
    # Embarked: Impute missing values with the most common port ('S')
    mode_embarked = df['Embarked'].mode()[0]
    df.fillna({'Embarked': mode_embarked}, inplace=True)
    
    # Cabin: Drop the Cabin column due to high sparsity (too many missing values)
    df.drop('Cabin', axis=1, inplace=True)
    
    # 2. Feature Engineering
    print("\nEngineering new features...")
    
    # FamilySize: Combine SibSp (siblings/spouses) and Parch (parents/children) + 1 (self)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # IsAlone: 1 if FamilySize is 1, else 0
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Title: Extract title from Name using regex
    def extract_title(name):
        title_search = re.search(' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return ""
        
    df['Title'] = df['Name'].apply(extract_title)
    
    # Consolidate rare titles
    rare_titles = ['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
    df['Title'] = df['Title'].replace(rare_titles, 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Sex: Convert to numerical (0 for male, 1 for female) for easier use in logic later
    df['Sex_Code'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # 3. Export Cleaned Data
    print(f"\nExporting cleaned dataset to {output_filepath}...")
    df.to_csv(output_filepath, index=False)
    print("Export complete.")
    
    # Display summary of cleaned data
    print("\nCleaned Data Summary:")
    print(df.info())
    print("\nFeature 'Title' distribution:")
    print(df['Title'].value_counts())
    print("\nFeature 'IsAlone' distribution:")
    print(df['IsAlone'].value_counts())
    
    return df

if __name__ == "__main__":
    input_file = "train.csv"
    output_file = "cleaned_titanic.csv"
    
    clean_df = clean_and_engineer(input_file, output_file)
