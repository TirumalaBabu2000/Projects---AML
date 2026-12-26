from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
words = ["Eating","Eat","Eaten","Running","Run","Ran","Runs","Runner","Runners","Jumping","Jumped","Jumps","Jumpers", "Swimming","Swim","Swam","Swims","Swimmer","Swimmers","Programming","Programmed","Programs","Programmer","Programmers", "History","Historical","Historically","Histories","Historian","Historians"]
print("WordNet Lemmatizer Results:")
for word in words:
    lemmatized_word = lemmatizer.lemmatize(word)
    print(f"Original: {word} -> Lemmatized: {lemmatized_word}")

# pos tagging for lemmatization
from nltk import pos_tag
print("\nWordNet Lemmatizer with POS Tagging Results:")
for word in words:
    pos = pos_tag([word])[0][1][0].lower()  # Get the first letter of the POS tag
    if pos == 'j':  # Adjective
        pos = 'a'
    elif pos == 'v':  # Verb
        pos = 'v'
    elif pos == 'n':  # Noun
        pos = 'n'
    elif pos == 'r':  # Adverb
        pos = 'r'
    else:
        pos = 'n'  # Default to noun if no match

    lemmatized_word = lemmatizer.lemmatize(word, pos)
    print(f"Original: {word} -> POS: {pos} -> Lemmatized: {lemmatized_word}")   
    