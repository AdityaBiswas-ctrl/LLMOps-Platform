"""Small TF-IDF retriever over the training set, used for the RAG benchmark setup."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class Retriever:
    def __init__(self, questions: list[str], answers: list[str]):
        self.answers = answers
        self.vec = TfidfVectorizer(stop_words="english")
        self.matrix = self.vec.fit_transform(questions)

    def top_k(self, query: str, k: int = 2) -> list[str]:
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        idx = scores.argsort()[::-1][:k]
        return [self.answers[i] for i in idx]
