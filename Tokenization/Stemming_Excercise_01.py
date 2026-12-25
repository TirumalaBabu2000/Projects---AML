

words = ["Eating","Eat","Eaten","Running","Run","Ran","Runs","Runner","Runners","Jumping","Jumped","Jumps","Jumpers", "Swimming","Swim","Swam","Swims","Swimmer","Swimmers","Programming","Programmed","Programs","Programmer","Programmers", "History","Historical","Historically","Histories","Historian","Historians"]

## Porter Stemmer
from nltk.stem import PorterStemmer
porter_stemmer = PorterStemmer()
print("Porter Stemmer Results:")
for word in words:
    stemmed_word = porter_stemmer.stem(word)
    print(f"Original: {word} -> Stemmed: {stemmed_word}")

