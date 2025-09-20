from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pandas as pd
import pickle
import os
from mlp import train_and_save_model, MLPFromScratch


def create_credit_risk_dataset(n_samples=1000):
    """Create synthetic credit risk dataset"""
    np.random.seed(42)
    income_above_threshold = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    previous_defaults = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    employment_stable = np.random.choice([0, 1], n_samples, p=[0.25, 0.75])
    debt_ratio_high = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    
    approve_base = (income_above_threshold == 1) & (employment_stable == 1) & \
                   ((previous_defaults == 0) | (debt_ratio_high == 0))
    noise = np.random.random(n_samples) < 0.1
    loan_approval = np.where(noise, 1 - approve_base.astype(int), approve_base.astype(int))
    
    return pd.DataFrame({
        'income_above_threshold': income_above_threshold,
        'previous_defaults': previous_defaults,
        'employment_stable': employment_stable,
        'debt_ratio_high': debt_ratio_high,
        'loan_approval': loan_approval
    })


def clean_data(dataset, target_col):
    """Clean dataset and prepare for training"""
    # Make a copy to avoid pandas warnings
    dataset = dataset.copy()
    
    # Remove missing target values
    dataset = dataset.dropna(subset=[target_col])
    
    # Fill missing features with median
    numeric_columns = dataset.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if col != target_col:
            dataset[col] = dataset[col].fillna(dataset[col].median())
    
    # Handle infinite values
    dataset = dataset.replace([np.inf, -np.inf], np.nan)
    for col in numeric_columns:
        if col != target_col:
            dataset[col] = dataset[col].fillna(dataset[col].median())
    
    return dataset


def prepare_and_train_models(dataset, project_type, target_col):
    """Train 3 models and save them"""
    project_folder = f"{project_type}_models"
    os.makedirs(project_folder, exist_ok=True)
    
    # Clean and prepare data
    dataset = clean_data(dataset, target_col)
    X = dataset.drop(columns=[target_col]).values
    y = dataset[target_col].values.astype(int)
    
    # Ensure binary classification
    unique_vals = np.unique(y)
    if len(unique_vals) != 2:
        y = np.where(y == unique_vals.min(), 0, 1)
    
    print(f"Dataset shape: {X.shape}, Classes: {np.bincount(y)}")
    
    # Normalize and split
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Train 3 models
    model_files = []
    for i in range(1, 4):
        print(f"\nModel {i} hyperparameters:")
        try:
            hidden_layers = list(map(int, input("Hidden layers (comma separated): ").split(",")))
            lr = float(input("Learning rate: "))
            epochs = int(input("Epochs: "))
            batch_size = int(input("Batch size: "))
        except:
            print("Using defaults...")
            hidden_layers = [16, 8] if project_type == "email" else [8, 4]
            lr = 0.01
            epochs = 100
            batch_size = 16
        
        model_name = f"{project_folder}/mlp_model_{i}.pkl"
        train_and_save_model(X_train, y_train, hidden_layers, lr, epochs, batch_size, model_name)
        model_files.append(model_name)
    
    # Save test data
    test_data = {'X_test': X_test, 'y_test': y_test, 'scaler': scaler, 
                'project_type': project_type, 'target_col': target_col}
    with open(f'{project_folder}/test_data.pkl', 'wb') as f:
        pickle.dump(test_data, f)
    
    return model_files, project_folder


if __name__ == "__main__":
    print("1. Email Spam Classification\n2. Credit Risk Assessment")
    choice = int(input("Select (1/2): "))
    
    if choice == 1:
        # Email project
        paths = ["dataset/updated_emails.csv", "updated_emails.csv"]
        data = None
        for path in paths:
            try:
                data = pd.read_csv(path)
                break
            except:
                continue
        
        if data is None:
            print("Email dataset not found!")
            exit()
            
        model_files, folder = prepare_and_train_models(data, "email", "is_spam")
        
    else:
        # Credit project
        paths = ["dataset/fake_cred.csv", "fake_cred.csv"]
        data = None
        for path in paths:
            try:
                data = pd.read_csv(path)
                break
            except:
                continue
        
        if data is None:
            data = create_credit_risk_dataset()
            target_col = "loan_approval"
        else:
            print("Columns:", list(data.columns))
            target_col = input("Target column: ").strip() or "loan_approval"
            
        model_files, folder = prepare_and_train_models(data, "credit", target_col)
    
    print(f"\nDone! Models saved in {folder}/")