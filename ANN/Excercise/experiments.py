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
data['Gender'] = label_encoder.fit_transform(data['Gender'])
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
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.callbacks import EarlyStopping, TensorBoard


#build ANN model
model = Sequential()
model.add(Input(shape=(X_train.shape[1],)))
model.add(Dense(units=64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(units=32, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(units=16, activation='relu'))
model.add(Dense(units=1, activation='sigmoid'))

#video tutorial implementation
model_1 = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation='relu'), ## 1st hidden layer connected to input layer
    Dropout(0.2), ## Dropout layer to prevent overfitting
    Dense(32, activation='relu'), ## 2nd hidden layer connected to 1st hidden layer
    Dropout(0.2), ## Dropout layer to prevent overfitting
    Dense(16, activation='relu'), ## 3rd hidden layer connected to 2nd hidden layer
    Dense(1, activation='sigmoid')]) ## Output layer connected to 3rd hidden layer

model_1.summary()

opt = tf.keras.optimizers.Adam(learning_rate=0.001)
## Compile the model
model_1.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

#set up the tensorboard callback
log_dir = "logs/fit/" + pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

#set up early stopping callback
early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# train the model
history = model_1.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100, batch_size=32, callbacks=[early_stopping_callback, tensorboard_callback])

#save the model in native Keras format
model_1.save('ann_model.keras')


## load the model for prediction
from keras.models import load_model
loaded_model = load_model('ann_model.keras', compile=False)

## load the OneHotEncoder and LabelEncoder from the pickle files
with open('one_hot_encoder.pkl', 'rb') as f:
    loaded_one_hot_encoder = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    loaded_label_encoder = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    loaded_scaler = pickle.load(f)

#example input data for prediction
example_data = pd.DataFrame({
    'CreditScore': [600],
    'Gender': ['Male'],
    'Age': [40],
    'Tenure': [3],
    'Balance': [60000],
    'NumOfProducts': [2],
    'HasCrCard': [1],
    'IsActiveMember': [1],
    'EstimatedSalary': [50000],
    'Geography': ['France']
}) 

#one hot encode the Geography column
example_data['Gender'] = loaded_label_encoder.transform(example_data['Gender'])
geo_applied_example = loaded_one_hot_encoder.transform(example_data[['Geography']])
geo_applied_example_df = pd.DataFrame(geo_applied_example.toarray(), columns=loaded_one_hot_encoder.get_feature_names_out(['Geography']))
example_data = pd.concat([example_data.drop(['Geography'], axis=1), geo_applied_example_df], axis=1)

#scale the features
example_data_scaled = loaded_scaler.transform(example_data)

#make prediction
prediction = loaded_model.predict(example_data_scaled)
print(f"Prediction (probability of churn): {prediction[0][0]}")

