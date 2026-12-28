from gensim.models import Word2Vec, keyedvectors
Statement = "INeuron Company is related to AI and Machine Learning. It provides various courses and training programs in the field of Artificial Intelligence, Deep Learning, and Data Science. The company aims to equip individuals with the necessary skills and knowledge to excel in the rapidly evolving tech industry."

#CBOW Model

sentences = [sentence.split() for sentence in Statement.split('. ') if sentence]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)

import gensim.downloader as api
# Load the pre-trained Word2Vec model
pretrained_model = api.load('word2vec-google-news-300')
vec_king = pretrained_model['king']
vec_queen = pretrained_model['queen']

print("Vector representation of 'king':", vec_king)
print("Vector representation of 'queen':", vec_queen)

print("Shape of 'king' vector:", vec_king.shape)
print("Shape of 'queen' vector:", vec_queen.shape)

pretrained_model.most_similar('Cricket')
pretrained_model.most_similar('Happy')  # Finding words most similar to 'Happy'
pretrained_model.similarity('Happy', 'Sad')  # Finding the similarity between 'Happy' and 'Sad'
vec = pretrained_model['King'] - pretrained_model['Man'] + pretrained_model['Woman']

print(pretrained_model.most_similar(positive=[vec]))