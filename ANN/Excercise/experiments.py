import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import pickle


data = pd.read_csv('/Users/tirumala/Documents/Projects - AIML/ANN/annclassification/Churn_Modelling.csv')
print(data.head(5))

#preprocessing the data
data = data.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

##Encode one categorical data
label_encoder = LabelEncoder()
data['Gender'] = LabelEncoder().fit_transform(data['Gender'])
print(data.head(5))

#one hot encoding for categorical data
One_Hot_Encoder = OneHotEncoder()
geo_applied = One_Hot_Encoder.fit_transform(data[['Geography']])

##print(geo_applied)

geo_applied_df = pd.DataFrame(geo_applied.toarray(), columns=One_Hot_Encoder.get_feature_names_out(['Geography']))
print(geo_applied_df.head(5))

#combine one hot encoded data with original data
data = pd.concat([data.drop(['Geography'], axis=1), geo_applied_df], axis=1)
print(data.head(5))

## save the encoded data to a pickle file
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

with open('one_hot_encoder.pkl', 'wb') as f:
    pickle.dump(One_Hot_Encoder, f)

#divide the data into dependent and independent features
X = data.drop(['Exited'], axis=1) #independent features
y = data['Exited'] #dependent feature

#split the data into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#scale these features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test) 

print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

#save the scaler to a pickle file
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

## ANN Implementation
import tensorflow as tf
from tensorflow import keras

