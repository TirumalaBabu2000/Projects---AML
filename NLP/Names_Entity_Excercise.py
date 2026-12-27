import nltk

sentence = "Efficiently managing resources is crucial for sustainable development. Poland has implemented various strategies to optimize resource utilization, including renewable energy initiatives and waste reduction programs. These efforts contribute to environmental conservation and economic growth."

words = nltk.word_tokenize(sentence)
pos_tag = nltk.pos_tag(words)
print(pos_tag)

NE = nltk.ne_chunk(pos_tag)
print(NE)

