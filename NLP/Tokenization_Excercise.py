from nltk import sent_tokenize, word_tokenize, wordpunct_tokenize, TreebankWordTokenizer

corpus = "This is a sample sentence for tokenization. Let's see how it works! We will use NLTK to tokenize this text into words and sentences. Tokenization is an essential step in natural language processing."

# Tokenize the corpus into sentences

sentences = sent_tokenize(corpus)
print("Tokenized Sentences:")
for i, sentence in enumerate(sentences):
    print(f"Sentence {i+1}: {sentence}")


# Tokenize the corpus into words
words = word_tokenize(corpus)
print("\nTokenized Words:")
for i, word in enumerate(words):
    print(f"Word {i+1}: {word}")


# word tokenization from sentence
print("\nWord Tokenization from Sentences:")
for i, sentence in enumerate(sentences):
    words_in_sentence = word_tokenize(sentence)
    print(f"Sentence {i+1} Words: {words_in_sentence}")

# Tokenize the corpus into words using wordpunct_tokenize
punctuated_words = wordpunct_tokenize(corpus)
print("\nTokenized Words using wordpunct_tokenize:")
for i, word in enumerate(punctuated_words):
    print(f"Word {i+1}: {word}")

# Tokenize the corpus into words using TreebankWordTokenizer
treebank_tokenizer = TreebankWordTokenizer()
treebank_words = treebank_tokenizer.tokenize(corpus)
print("\nTokenized Words using TreebankWordTokenizer:")
for i, word in enumerate(treebank_words):
    print(f"Word {i+1}: {word}")