# 💬 AI Sentiment Analyzer

A Machine Learning based Sentiment Analysis Web App built using Python and Streamlit.

The application predicts whether a user comment is:

- 😊 Positive
- 😠 Negative

---

# 🌐 Live Demo

👉 [Open Web App](https://ai-sentiment-analyzer-mhuq4zyqm78h4gg6rt5mbf.streamlit.app/)

---

# 🚀 Features

- Beautiful Streamlit UI
- Real-time Sentiment Prediction
- Confidence Score Display
- NLP Text Preprocessing
- TF-IDF Vectorization
- Logistic Regression Model

---

# 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Joblib

---

# 📂 Project Structure

```bash
NLP_Project/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── positive.csv
│   └── negative.csv
│
├── model/
│   ├── model.pkl
│   └── vectorizer.pkl
```

---

# ⚙️ Installation

## Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# 🧠 Train the Model

Run the following command:

```bash
python train.py
```

This will:

- Clean the text data
- Train the model
- Save the trained model
- Save the TF-IDF vectorizer

---

# 🌐 Run the Streamlit App

```bash
streamlit run app.py
```

---

# 🧪 Example Comments

## Positive

```text
I really love this product
```

## Negative

```text
This is the worst service ever
```
````