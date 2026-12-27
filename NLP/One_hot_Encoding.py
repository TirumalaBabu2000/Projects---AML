# this py file contains code for one hot encoding of categorical variables in NLP tasks

sentences = ["I love programming", "Python is great", "I enjoy learning new things", "Natural Language Processing is fascinating", "One-hot encoding is a useful technique", "Machine learning is a subset of artificial intelligence", "Deep learning is a powerful tool", "Data science is an interdisciplinary field", "Big data is transforming industries", "Artificial intelligence is the future"]
from nltk.tokenize import word_tokenize

tokenized_sentences = [word_tokenize(sentence) for sentence in sentences]
#create a vocabulary of unique words
vocabulary = set(word for sentence in tokenized_sentences for word in sentence)
# create a mapping of words to indices
word_to_index = {word: index for index, word in enumerate(vocabulary)}
# create one-hot encoded vectors for each sentence
one_hot_encoded_sentences = []
for sentence in tokenized_sentences:
    one_hot_vector = [0] * len(vocabulary)
    for word in sentence:
        index = word_to_index[word]
        one_hot_vector[index] = 1
    one_hot_encoded_sentences.append(one_hot_vector)
print("Vocabulary:", vocabulary)
print("Word to Index Mapping:", word_to_index)
print("One-hot Encoded Sentences:", one_hot_encoded_sentences)

#advantages and disadvantages of one-hot encoding
#Advantages:
#1. Simplicity: One-hot encoding is easy to implement and understand.
#2. No Assumptions: It does not make any assumptions about the relationships between categories
#3. Compatibility: It is compatible with many machine learning algorithms that require numerical input.
#Disadvantages:
#1. High Dimensionality: One-hot encoding can lead to high-dimensional feature spaces, which can increase computational complexity and memory usage.
#2. Sparsity: The resulting vectors are sparse, meaning that most of the elements are zero, which can lead to inefficiencies in storage and computation.
#3. Lack of Semantic Meaning: One-hot encoding does not capture any semantic meaning or relationships between categories, which can limit its effectiveness in certain NLP tasks.   
