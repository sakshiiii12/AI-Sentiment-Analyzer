import pandas as pd
import nltk
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download Requirements
nltk.download("stopwords")


# Load Dataset
neg = pd.read_csv("data/negative.csv")
pos = pd.read_csv("data/positive.csv")

# Concatente the datasets
df = pd.concat([neg,pos]).reset_index()

# Remove the unnamed columne
df = df.drop(columns=["Unnamed: 0","index"])

# Shape of the dataset
print("Dataset Shape :",df.shape)

# Text Cleaning
corpus = []
stemmer = PorterStemmer()
stopword = set(stopwords.words("english"))

for i in range(len(df)):
    review = re.sub('[^a-zA-z]'," ",df['text'][i])
    review = review.lower()
    review = review.split()
    review = [ stemmer.stem(word) for word in review if word not in stopword]
    review = " ".join(review)
    corpus.append(review)

print("Data Cleaning Completed...")

# Feature Engineering (TF-IDF Vectors)
from sklearn.feature_extraction.text import TfidfVectorizer

tdidf = TfidfVectorizer(max_features=5000)

X = tdidf.fit_transform(corpus)
y = pd.get_dummies(df['status'])
y = y.iloc[:,1].values
y = y.astype(np.int8)

print("Feature Engineering Completed...")

# Dataset Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,y,random_state=42, test_size=0.1)

print("Data Split Done..")

# Model Training 
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train,y_train)

print("Model Trainging Completed...")

# Prediction 
y_pred = model.predict(X_test)

# Model Evulation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

acc = accuracy_score(y_pred, y_test)
cm = confusion_matrix(y_pred, y_test)
cr = classification_report(y_pred,y_test)

print(acc)
print(cm)
print(cr)

# file = open('accuracy_report.txt','wb')
# data = str(str(acc)+"\n"+str(cm)+"\n"+str(cr))
# file.write(data)
# file.close()

# Model Save
import joblib
joblib.dump(model,'model/model.pkl')
joblib.dump(tdidf, 'model/vectorizer.pkl')

print("Model Saved Successfully!")