import json
import random
import pickle

import numpy as np
import nltk
import tensorflow as tf

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()


with open("intents.json", "r") as file:
    intents = json.load(file)


words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))


model = tf.keras.models.load_model("chatbot_model.keras")

print("Chatbot loaded successfully!")

def bag_of_words(sentence, words):
    
    sentence_words = nltk.word_tokenize(sentence)

    
    sentence_words = [stemmer.stem(word.lower()) for word in sentence_words]

    
    bag = [0] * len(words)

    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1

    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence, words)

    result = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25

    results = [
        [i, r]
        for i, r in enumerate(result)
        if r > ERROR_THRESHOLD
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:
        return_list.append(classes[r[0]])

    return return_list

def get_response(intents_list, intents_json):

    if len(intents_list) == 0:
        return "Sorry, I didn't understand that. Please ask about orders, delivery, payments, returns, or cancellations."

    tag = intents_list[0]

    for intent in intents_json["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand that."

print("EasyBuy Chatbot is running!")
print("Type 'quit' to exit.")

while True:

    message = input("You: ")

    if message.lower() == "quit":
        print("Bot: Goodbye!")
        break

    intents_list = predict_class(message)

    response = get_response(intents_list, intents)

    print("Bot:", response)