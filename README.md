# Phishing Email Detection Model

A machine learning program that classifies an email as **Phishing** or **Safe**, built with Python and Scikit-learn.

## Features
- Trains on phishing and safe emails
- Extracts URL features (number of links, IP address links, `http` links) and suspicious keywords
- Converts email text into numbers using TF-IDF
- Classifies emails using Logistic Regression
- Shows accuracy, classification report and confusion matrix
- Checks an email given by the user

## Requirements
- Python 3
- pandas, scikit-learn, scipy

```
pip install pandas scikit-learn scipy
```

## How to Run
```
python3 p_email.py
```
Type the email in one line and press Enter.

In an online compiler, type the email in the **Input** tab before clicking **Run Code**.

## How It Works
1. Load the dataset (1 = Phishing, 0 = Safe)
2. Split it into 80% training and 20% testing data
3. Extract text, URL and keyword features
4. Train the Logistic Regression model
5. Test the model and show the results
6. Classify the user's email

## Results
On the 6 test emails:

- Accuracy: 1.00
- Confusion Matrix:

|                 | Predicted Safe | Predicted Phishing |
|-----------------|----------------|--------------------|
| Actual Safe     | 3              | 0                  |
| Actual Phishing | 0              | 3                  |

## Limitations
- The dataset is very small (30 hand-written sample emails), so the accuracy does not show real-world performance.
- Only English emails are covered.

## Future Improvements
- Train on a large public phishing email dataset
- Add more URL features
- Build a simple web interface
