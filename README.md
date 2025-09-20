# MLP from Scratch for Classification (Week 3 Project)

This project, the third in our weekly Deep Learning series, implements a Multi-Layer Perceptron (MLP) from scratch using Python and NumPy. It is designed to perform binary classification on two different datasets: Email Spam and Credit Risk Assessment.

## Project Structure

```
.
├── credit_models/      # Stores models and data for the Credit Risk project
├── dataset/
│   ├── fake_cred.csv
│   └── updated_emails.csv
├── email_models/       # Stores models and data for the Email Spam project
└── src/
    ├── mlp.py          # Core MLP implementation from scratch
    ├── train.py        # Script to train models
    └── val.py          # Script to evaluate trained models
```

## Features

- **MLP from Scratch**: The core neural network is built using only NumPy in [`src/mlp.py`](src/mlp.py).
- **Customizable Architecture**: Users can define the number and size of hidden layers, learning rate, epochs, and batch size during training.
- **Two Classification Tasks**:
    1.  **Email Spam Classification**: Uses the [`dataset/updated_emails.csv`](dataset/updated_emails.csv) dataset.
    2.  **Credit Risk Assessment**: Uses the [`dataset/fake_cred.csv`](dataset/fake_cred.csv) dataset or generates a synthetic one if the file is missing.
- **Training and Evaluation**: Separate, easy-to-use scripts for training ([`src/train.py`](src/train.py)) and evaluating ([`src/val.py`](src/val.py)) models.
- **Model Persistence**: Trained models are saved as `.pkl` files for later use.

## Theoretical Concepts

This implementation is based on several fundamental concepts of neural networks:

-   **Perceptron**: The simplest form of a neural network, a single perceptron takes multiple binary inputs, applies weights to them, and fires (outputs 1) if the sum exceeds a certain threshold. An MLP is essentially a network of multiple layers of these perceptrons.

-   **Multi-Layer Perceptron (MLP)**: An MLP consists of at least three layers of nodes: an input layer, one or more hidden layers, and an output layer. Each node is a neuron (or perceptron) with a non-linear activation function. The MLP's ability to learn non-linear relationships makes it more powerful than a single perceptron.

-   **Backpropagation**: This is the algorithm used to train the MLP. It works by calculating the error (loss) at the output layer and propagating this error backward through the network, layer by layer. As it moves backward, it calculates the gradient of the loss function with respect to the weights and biases of each layer.

-   **Mini-Batch Gradient Descent**: To update the network's weights, we use gradient descent. Instead of calculating the gradient on the entire dataset at once (batch gradient descent) or on a single sample (stochastic gradient descent), we use mini-batches. The training data is divided into small batches, and the model's parameters are updated after each batch. This approach offers a balance between the computational efficiency of batch gradient descent and the faster convergence of stochastic gradient descent.

-   **Activation Function (Sigmoid)**: The sigmoid function is used in the hidden and output layers. It squashes the output of each neuron to a value between 0 and 1. This is particularly useful in the output layer for binary classification, as the output can be interpreted as a probability.

## How to Use

### 1. Train Models

Run the training script from the root directory of the project. You will be prompted to choose a project and then to enter hyperparameters for three different models.

```sh
python src/train.py
```

You can either provide custom hyperparameters or press Enter to use the default settings. The script will:
- Preprocess the data (clean, scale, and split).
- Train three MLP models with the specified configurations.
- Save the trained models and test data into the corresponding `email_models/` or `credit_models/` directory.

### 2. Evaluate Models

After training, run the evaluation script.

```sh
python src/val.py
```

If models for more than one project are found, you will be prompted to select which project to evaluate. The script will load the test data and the three trained models, then print the accuracy for each model.