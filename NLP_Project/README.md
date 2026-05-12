````markdown id="n7gq3e"
# 💬 Sentiment Analysis Web App

This is a Machine Learning based Sentiment Analysis Web Application built using Python and Streamlit.

The app predicts whether a user comment is:

- 😊 Positive
- 😠 Negative

---

# 🚀 Technologies Used

- Python
- Streamlit
- Pandas
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression

---

# 📂 Project Structure

```bash
project/
│
├── app.py
├── train.py
│
├── data/
│   ├── positive.csv
│   └── negative.csv
│
├── model/
│   ├── model.pkl
│   └── vectorizer.pkl
````

---

# ⚙️ Install Required Libraries

```bash
pip install pandas numpy nltk scikit-learn streamlit joblib
```

---

# 🧠 Train the Model

Run:

```bash
python train.py
```

This will save:

* model.pkl
* vectorizer.pkl

inside the `model/` folder.

---

# 🌐 Run the Streamlit App

```bash
streamlit run app.py
```

---

# ✨ Features

* User Friendly Interface
* Real-time Prediction
* Positive/Negative Detection
* Confidence Score
* Beautiful Streamlit UI

---

# 👩‍💻 Author

Sakshi Yadav

```
```
