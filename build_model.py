import json
import pickle
import random

import numpy as np
import nltk
import tensorflow as tf

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

import json
with open('intents.json') as json_data:
    intents = json.load(json_data)

words = []
classes = []
documents = []
ignore_words = ['?']

for intent in intents['intents']:
    for pattern in intent['patterns']:

        w = nltk.word_tokenize(pattern)

        words.extend(w)

        documents.append((w, intent['tag']))

        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [stemmer.stem(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))


classes = sorted(list(set(classes)))


training = []
output_empty = [0] * len(classes)


for doc in documents:

    
    bag = []

    pattern_words = doc[0]

    pattern_words = [stemmer.stem(word.lower()) for word in pattern_words]

    
    for w in words:
        bag.append(1 if w in pattern_words else 0)

    
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1

    training.append([bag, output_row])


random.shuffle(training)


training = np.array(training, dtype=object)


train_x = list(training[:, 0])
train_y = list(training[:, 1])

pickle.dump(words, open("words.pkl", "wb"))
pickle.dump(classes, open("classes.pkl", "wb"))


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(len(train_x[0]),)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(len(train_y[0]), activation='softmax')
])

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    np.array(train_x),
    np.array(train_y),
    epochs=200,
    batch_size=8,
    verbose=1
)

model.save("chatbot_model.keras")

print("Model training completed and saved!")



