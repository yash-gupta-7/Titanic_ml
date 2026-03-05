import csv

def load_titanic_data(filepath):
    """
    Loads the Titanic dataset manually without using Pandas.
    Extracts the 'Age' column into a Python list.
    """
    age_list = []
    
    try:
        with open(filepath, mode='r', encoding='utf-8') as file:
            reader = csv.reader(file)
            headers = next(reader)
            
            # Find the index of the 'Age' column
            if 'Age' in headers:
                age_index = headers.index('Age')
            else:
                raise ValueError("Column 'Age' not found in the dataset.")
            
            # Extract ages into a python list
            for row in reader:
                age_value = row[age_index]
                if age_value: # Check if age is not empty
                    age_list.append(float(age_value))
                else:
                    age_list.append(None) # Keep None for missing values to maintain row alignment if needed
                    
    except FileNotFoundError:
        print(f"Error: The file {filepath} was not found.")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None
        
    return age_list

if __name__ == "__main__":
    filepath = "train.csv"
    print(f"Loading data from {filepath}...")
    
    extracted_ages = load_titanic_data(filepath)
    
    if extracted_ages is not None:
        print(f"\nSuccessfully extracted {len(extracted_ages)} records.")
        print(f"First 10 ages in the list: {extracted_ages[:10]}")
        
        # Calculate some basic stats to verify
        valid_ages = [age for age in extracted_ages if age is not None]
        if valid_ages:
            print(f"\nBasic Stats (excluding missing values):")
            print(f"Total valid ages: {len(valid_ages)}")
            print(f"Average age: {sum(valid_ages) / len(valid_ages):.2f}")
            print(f"Minimum age: {min(valid_ages)}")
            print(f"Maximum age: {max(valid_ages)}")
        
