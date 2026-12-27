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

# creating the Bag of Words model
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=2500)
X = cv.fit_transform(corpus).toarray()
print(X)
print(X.shape)

#binary bag of words model
cv2 = CountVectorizer(max_features=2500, binary=True)
X2 = cv2.fit_transform(corpus).toarray()
print(X2)
print(X2.shape)

Voc = cv.vocabulary_
print(Voc)

## Create the Bag OF Words model with ngram
from sklearn.feature_extraction.text import CountVectorizer
## for Binary BOW enable binary=True
cv=CountVectorizer(max_features=2500,binary=True,ngram_range=(2,3))
X=cv.fit_transform(corpus).toarray()