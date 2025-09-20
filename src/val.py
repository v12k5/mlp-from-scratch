from sklearn.metrics import accuracy_score
import pandas as pd
import pickle
import os
from mlp import MLPFromScratch


def load_test_data(project_folder):
    """Load test data from pickle file"""
    try:
        with open(f'{project_folder}/test_data.pkl', 'rb') as f:
            test_data = pickle.load(f)
        return test_data['X_test'], test_data['y_test']
    except FileNotFoundError:
        print(f"Error: {project_folder}/test_data.pkl not found. Run train.py first.")
        return None, None


def evaluate_models(model_files, X_test, y_test):
    """Evaluate models and print accuracy"""
    for i, model_file in enumerate(model_files, start=1):
        try:
            mlp = MLPFromScratch.load(model_file)
            y_pred = mlp.predict(X_test).flatten()
            accuracy = accuracy_score(y_test, y_pred)
            print(f"Model {i} Accuracy: {accuracy:.4f}")
        except FileNotFoundError:
            print(f"Model {i}: File not found")
        except Exception as e:
            print(f"Model {i}: Error - {e}")


def find_projects():
    """Find available trained projects"""
    projects = []
    if os.path.exists('email_models/test_data.pkl'):
        projects.append(('email_models', 'Email Spam'))
    if os.path.exists('credit_models/test_data.pkl'):
        projects.append(('credit_models', 'Credit Risk'))
    return projects


if __name__ == "__main__":
    projects = find_projects()
    
    if not projects:
        print("No trained models found. Run train.py first.")
        exit()
    
    if len(projects) > 1:
        print("Available projects:")
        for i, (_, name) in enumerate(projects, 1):
            print(f"{i}. {name}")
        choice = int(input("Select project: ")) - 1
        project_folder, project_name = projects[choice]
    else:
        project_folder, project_name = projects[0]
    
    print(f"\nEvaluating {project_name} Models:")
    
    X_test, y_test = load_test_data(project_folder)
    if X_test is not None:
        model_files = [f"{project_folder}/mlp_model_{i}.pkl" for i in range(1, 4)]
        evaluate_models(model_files, X_test, y_test)