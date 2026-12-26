from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

## Speech Of DR APJ Abdul Kalam
paragraph = """I have three visions for India. In 3000 years of our history, people from all over 
               the world have come and invaded us, captured our lands, conquered our minds. 
               From Alexander onwards, the Greeks, the Turks, the Moguls, the Portuguese, the British,
               the French, the Dutch, all of them came and looted us, took over what was ours. 
               Yet we have not done this to any other nation. We have not conquered anyone. 
               We have not grabbed their land, their culture, 
               their history and tried to enforce our way of life on them. 
               Why? Because we respect the freedom of others.That is why my 
               first vision is that of freedom. I believe that India got its first vision of 
               this in 1857, when we started the War of Independence. It is this freedom that
               we must protect and nurture and build on. If we are not free, no one will respect us.
               My second vision for India’s development. For fifty years we have been a developing nation.
               It is time we see ourselves as a developed nation. We are among the top 5 nations of the world
               in terms of GDP. We have a 10 percent growth rate in most areas. Our poverty levels are falling.
               Our achievements are being globally recognised today. Yet we lack the self-confidence to
               see ourselves as a developed nation, self-reliant and self-assured. Isn’t this incorrect?
               I have a third vision. India must stand up to the world. Because I believe that unless India 
               stands up to the world, no one will respect us. Only strength respects strength. We must be 
               strong not only as a military power but also as an economic power. Both must go hand-in-hand. 
               My good fortune was to have worked with three great minds. Dr. Vikram Sarabhai of the Dept. of 
               space, Professor Satish Dhawan, who succeeded him and Dr. Brahm Prakash, father of nuclear material.
               I was lucky to have worked with all three of them closely and consider this the great opportunity of my life. 
               I see four milestones in my career"""


sentences = sent_tokenize(paragraph)

## Apply Stop Words Removal and then apply stemming using Porter Stemmer
stop_words = set(stopwords.words('english'))
porter_stemmer = PorterStemmer()

for sentence in sentences:
    words = word_tokenize(sentence)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    stemmed_words = [porter_stemmer.stem(word) for word in filtered_words]
    print(f"Original: {sentence}")
    print(f"Filtered and Stemmed: {stemmed_words}")
    print()

## Apply Stop Words Removal and then apply stemming using Snowball Stemmer
snowball_stemmer = SnowballStemmer("english")
for sentence in sentences:
    words = word_tokenize(sentence)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    stemmed_words = [snowball_stemmer.stem(word) for word in filtered_words]
    print(f"Original: {sentence}")
    print(f"Filtered and Stemmed: {stemmed_words}")
    print()


### Apply Stop Words Removal and then apply lemmatization using WordNet Lemmatizer
lemmatizer = WordNetLemmatizer()
for sentence in sentences:
    words = word_tokenize(sentence)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_words]
    print(f"Original: {sentence}")
    print(f"Filtered and Lemmatized: {lemmatized_words}")
    print()

## apply Stop Words Removal and then apply lemmatization using WordNet Lemmatizer with POS tagging
from nltk import pos_tag
for sentence in sentences:  
    words = word_tokenize(sentence)
    filtered_words = [word for word in words if word.lower() not in stop_words]
    lemmatized_words_with_pos = []
    for word in filtered_words:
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
        lemmatized_words_with_pos.append(lemmatized_word)

    print(f"Original: {sentence}")
    print(f"Filtered and Lemmatized with POS: {lemmatized_words_with_pos}")
    print()