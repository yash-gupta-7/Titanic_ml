import pandas as pd
import numpy as np

def manual_survival_prediction(filepath):
    print(f"Loading cleaned data from {filepath} for manual prediction...")
    df = pd.read_csv(filepath)
    
    # We will use NumPy arrays for the logical operations as required
    # Relevant features: Pclass (1, 2, 3), Sex_Code (0=male, 1=female), Age, IsAlone
    
    # Extract columns to NumPy arrays
    pclass = df['Pclass'].to_numpy()
    sex = df['Sex_Code'].to_numpy()
    age = df['Age'].to_numpy()
    is_alone = df['IsAlone'].to_numpy()
    actual_survived = df['Survived'].to_numpy()
    
    # Initialize predictions array with zeros (assume everyone dies initially)
    predictions = np.zeros(len(df), dtype=int)
    
    # --- Manual Scoring Logic ---
    # Business logic interpretation (built from basic Titanic domain knowledge):
    # Rule 1: "Women and Children First"
    #   - Females generally survive, especially in 1st/2nd class.
    #   - Children (age < 15) have a higher chance of survival regardless of sex.
    # Rule 2: Adult males in 2nd/3rd class generally perish.
    # Rule 3: Adult females in 3rd class who are large families might perish, 
    #         but we'll keep it simple for this baseline logic.
    
    # Vectorized NumPy conditions
    is_female = (sex == 1)
    is_child = (age < 15)
    is_first_class = (pclass == 1)
    
    # Apply Rule 1a: All females in 1st and 2nd class survive
    predictions[(is_female) & (pclass <= 2)] = 1
    
    # Apply Rule 1b: Children (under 15) survive
    predictions[is_child] = 1
    
    # Apply Rule 1c: Females in 3rd class who are NOT alone have a slightly better chance 
    # (Optional nuance, let's say we predict they survive)
    predictions[(is_female) & (pclass == 3) & (is_alone == 0)] = 1
    
    # --- Evaluation ---
    # Calculate accuracy comparing predictions array to actual_survived array
    correct_predictions = np.sum(predictions == actual_survived)
    total_samples = len(actual_survived)
    accuracy = correct_predictions / total_samples
    
    print("\n--- Model Evaluation ---")
    print(f"Total Passengers: {total_samples}")
    print(f"Correct Predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    
    # Store predictions back in the dataframe for inspection if needed
    df['Predicted_Survived'] = predictions
    return df, accuracy

if __name__ == "__main__":
    cleaned_file = "cleaned_titanic.csv"
    resulting_df, acc = manual_survival_prediction(cleaned_file)
    print("\nSample of predictions vs actual:")
    print(resulting_df[['PassengerId', 'Sex', 'Age', 'Pclass', 'Survived', 'Predicted_Survived']].head(10))
