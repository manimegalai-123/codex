import pandas as pd
import numpy as np

import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, classification_report

nltk.download('stopwords')


import pandas as pd

data = pd.read_csv("SMSSpamCollection", sep='\t', header=None, names=['label', 'message'])

print(data.head())



#  Preprocessing
def preprocess(text):
    # lowercasing
    text = text.lower() 
    # remove non-alphabets                                
    text = re.sub(r'[^a-zA-Z\s]', '', text) 
    # tokenization
    tokens = text.split()                                
    tokens = [word for word in tokens if word not in stopwords.words('english')]  # remove stopwords
    return " ".join(tokens)

data['clean'] = data['message'].apply(preprocess)

print("Sample cleaned text:\n", data['clean'].head())

# Use CountVectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean'])
y = data['label'].map({'ham':0, 'spam':1})   

#  train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# call the model
model = MultinomialNB()
model.fit(X_train, y_train)
y_prediction = model.predict(X_test)

# call the model
modellr = LogisticRegression(max_iter=200)
modellr.fit(X_train, y_train)
y_predict = modellr.predict(X_test)

##-----naive bayes-----##
print("Accuracy:", accuracy_score(y_test, y_prediction))
print("Precision:", precision_score(y_test, y_prediction))
print("F1 Score:", f1_score(y_test, y_prediction))
print(classification_report(y_test, y_prediction))

##---logistic regression---##
print("Accuracy:", accuracy_score(y_test, y_predict))
print("Precision:", precision_score(y_test, y_predict))
print("F1 Score:", f1_score(y_test, y_predict))
print(classification_report(y_test, y_predict))
