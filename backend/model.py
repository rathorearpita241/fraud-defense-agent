from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class FraudModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression()

        texts = [
            "Your account is blocked verify immediately",
            "Send OTP to confirm transaction",
            "Your bank account will be suspended click link",
            "Hello how are you today",
            "Meeting scheduled tomorrow",
            "Let's have lunch"
        ]

        labels = [1, 1, 1, 0, 0, 0]

        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        prob = self.model.predict_proba(X)[0][1]
        return prob
