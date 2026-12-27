import pandas as pd
import numpy as np
import re
from pathlib import Path

dataset_path = Path(__file__).resolve().parents[1] / "Datasets" / "spam.csv"
message = pd.read_csv(
    dataset_path,
    encoding='latin-1',
    usecols=[0, 1],
    names=["label", "message"],
    header=0,
)

# data cleaning and preprocessing
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

corpus = []
for i in range(0, len(message)):
    review = re.sub('[^a-zA-Z]', ' ', message['message'][i])
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if not word in set(stopwords.words('english'))]
    review = ' '.join(review)
    corpus.append(review)

# implementing lemmatization
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

for i in range(0, len(corpus)):
    review = corpus[i].split()
    review = [lemmatizer.lemmatize(word) for word in review]
    review = ' '.join(review)
    corpus[i] = review

# creating TF-IDF model
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features=2500)
X = tfidf.fit_transform(corpus).toarray()
print(X)
print(X.shape)

np.set_printoptions(edgeitems=30, linewidth=100000, formatter=dict(float=lambda x: "%.3g" % x))


tfidf = TfidfVectorizer(max_features=2500, ngram_range=(2, 2))
X = tfidf.fit_transform(corpus).toarray()
print(tfidf.vocabulary_)