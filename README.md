# Machine Learning Lab 3 – Find-S and Candidate Elimination

## Overview

This project demonstrates two fundamental **concept learning algorithms** in Machine Learning:

* **Find-S Algorithm**
* **Candidate Elimination Algorithm**

The algorithms are implemented from scratch using **Python** and applied to a small training dataset containing different weather conditions and whether a person enjoys playing a sport.

The project demonstrates how a machine learning system can learn hypotheses from positive and negative training examples and gradually identify the concepts that best describe the target class.

---

## Objectives

* Understand the concept of **hypothesis-based learning**.
* Implement the **Find-S algorithm** using Python.
* Implement the **Candidate Elimination algorithm** using Python.
* Learn how positive and negative training examples affect hypotheses.
* Understand the concept of **Specific (S)** and **General (G)** boundaries.
* Determine the final hypothesis from a given training dataset.
* Compare the learning process of Find-S and Candidate Elimination.

---

## Dataset

The project uses the **EnjoySport dataset**, a commonly used example for understanding concept learning algorithms.

The dataset contains **10 training examples** and the following attributes:

| Feature      | Description                                 |
| ------------ | ------------------------------------------- |
| `Sky`        | Weather condition – Sunny, Rainy, or Cloudy |
| `AirTemp`    | Air temperature – Warm or Cold              |
| `Humidity`   | Humidity level – High or Normal             |
| `Wind`       | Wind condition – Strong or Weak             |
| `Water`      | Water temperature – Warm or Cool            |
| `Forecast`   | Weather forecast – Same or Change           |
| `EnjoySport` | Target class – Yes or No                    |

The objective is to learn the conditions under which the sport is enjoyed.

---

## Technologies Used

* **Python 3.x**
* **Google Colab / Jupyter Notebook**
* **Pandas**
* **NumPy**

---

## Project Structure

```text
Machine-Learning_Lab3/
│
├── B_B1_14_Shreya Sharma_ml_lab3.ipynb
├── enjoy.csv
└── README.md
```

---

## Workflow

The project follows these major steps:

### 1. Import Required Libraries

The project begins by importing Pandas and NumPy for data handling and array operations.

```python
import pandas as pd
import numpy as np
```

### 2. Load the Dataset

The `enjoy.csv` dataset is loaded using Pandas.

```python
df = pd.read_csv("enjoy.csv")
```

### 3. Explore the Dataset

The first and last records of the dataset are displayed using:

```python
df.head()
df.tail()
```

This provides an overview of the training examples and their corresponding target values.

### 4. Separate Features and Target

The dataset is divided into:

* **X:** Input attributes
* **Y:** Target variable (`EnjoySport`)

```python
x = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
```

---

# Find-S Algorithm

## What is Find-S?

The **Find-S algorithm** is a simple concept learning algorithm that finds the **most specific hypothesis** consistent with the positive training examples.

The algorithm:

1. Starts with no hypothesis.
2. Finds the first positive example.
3. Uses it as the initial hypothesis.
4. Compares subsequent positive examples.
5. Generalizes the hypothesis wherever the examples differ.
6. Ignores negative examples.

---

## Find-S Implementation

The notebook implements the Find-S algorithm from scratch.

The hypothesis is updated whenever a positive training example differs from the current hypothesis.

A `?` represents a generalized attribute that can take any value.

### Final Find-S Hypothesis

For the given dataset, the final hypothesis obtained is:

```text
['Sunny' 'Warm' '?' '?' '?' '?']
```

This means that the learned concept requires:

```text
Sky     = Sunny
AirTemp = Warm
```

while the remaining attributes can have any value.

---

# Candidate Elimination Algorithm

## What is Candidate Elimination?

The **Candidate Elimination algorithm** maintains the set of hypotheses that are consistent with all available training examples.

It maintains two boundaries:

### Specific Boundary (S)

The most specific hypothesis consistent with the training data.

### General Boundary (G)

The most general hypotheses consistent with the training data.

As each training example is processed, the boundaries are updated based on whether the example is positive or negative.

---

## Candidate Elimination Process

For each training example:

* **Positive example:** Generalize the Specific boundary when required.
* **Negative example:** Specialize the General boundary to exclude the negative example.
* Continue updating the boundaries until all training examples have been processed.

The notebook displays the evolution of both boundaries after every training example.

---

## Final Hypotheses

### Final Specific Hypothesis

```text
['Sunny' 'Warm' '?' '?' '?' '?']
```

### General Boundary

The notebook maintains a set of general hypotheses represented using `?`, showing the possible hypotheses that remain consistent with the training examples.

---

## Key Concepts Demonstrated

### Hypothesis

A hypothesis represents a possible rule or concept learned from the training examples.

### Specific Hypothesis

A hypothesis containing more restrictive conditions.

Example:

```text
['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
```

### General Hypothesis

A hypothesis that allows multiple possible values.

Example:

```text
['?', '?', '?', '?', '?', '?']
```

### `?` Symbol

The `?` symbol represents an attribute that can take **any value**.

---

## Find-S vs Candidate Elimination

| Feature                          | Find-S                                   | Candidate Elimination              |
| -------------------------------- | ---------------------------------------- | ---------------------------------- |
| Uses positive examples           | Yes                                      | Yes                                |
| Uses negative examples           | No                                       | Yes                                |
| Maintains Specific boundary      | Yes                                      | Yes                                |
| Maintains General boundary       | No                                       | Yes                                |
| Produces one specific hypothesis | Yes                                      | Maintains version space            |
| Complexity                       | Simple                                   | More complex                       |
| Main purpose                     | Find most specific consistent hypothesis | Maintain all consistent hypotheses |

---

## Output

The project produces:

* Dataset preview using `head()` and `tail()`
* Feature and target separation
* Step-by-step Find-S hypothesis updates
* Final Find-S hypothesis
* Initial Specific and General boundaries
* Step-by-step Candidate Elimination updates
* Final Specific boundary
* Final General boundary

---

## Example Final Result

For the given `EnjoySport` dataset, the Find-S algorithm produces:

```text
Final Hypothesis:
['Sunny' 'Warm' '?' '?' '?' '?']
```

This indicates that the learned concept primarily depends on the conditions **Sunny** and **Warm**, while the other attributes are generalized.

---

## Libraries Required

Install the required libraries using:

```bash
pip install pandas numpy
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Shreyaa-spax/Machine-Learning_Lab3.git
```

### 2. Open the project

```bash
cd Machine-Learning_Lab3
```

### 3. Install dependencies

```bash
pip install pandas numpy
```

### 4. Open the notebook

The notebook can be opened using Jupyter:

```bash
jupyter notebook
```

or uploaded directly to **Google Colab**.

Open:

```text
B_B1_14_Shreya Sharma_ml_lab3.ipynb
```

Make sure `enjoy.csv` is available in the working directory before running the notebook.

---

## Applications

Concept learning and hypothesis-based learning techniques are useful for understanding:

* Rule-based classification
* Pattern recognition
* Decision-making systems
* Knowledge representation
* Machine learning fundamentals
* Hypothesis space exploration
* Classification rule generation

---

## Conclusion

This project demonstrates the implementation of two important concept learning algorithms: **Find-S** and **Candidate Elimination**.

The Find-S algorithm identifies the most specific hypothesis consistent with positive examples, while Candidate Elimination maintains both specific and general boundaries to represent the set of hypotheses consistent with the training data.

Through the `EnjoySport` dataset, the project provides a practical understanding of how machine learning algorithms progressively learn concepts from labeled examples.

---

## Author

**Shreya Sharma**

B.Tech Computer Science Engineering (AI & ML)

Ramdeobaba University, Nagpur

---

## License

This project is created for **educational and academic purposes** as part of a Machine Learning Laboratory assignment.
