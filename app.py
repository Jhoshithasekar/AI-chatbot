import json
import random
import pickle

import chainlit as cl
import nltk
import numpy as np
import tensorflow as tf

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

with open("intents.json", "r") as file:
    intents = json.load(file)

words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))


model = tf.keras.models.load_model("chatbot_model.keras")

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

    results = []

    for i, r in enumerate(result):
        if r > ERROR_THRESHOLD:
            results.append([i, r])

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:
        return_list.append(classes[r[0]])

    return return_list


def get_response(intents_list, intents_json):

    if len(intents_list) == 0:
        return "Sorry, I didn't understand that."

    tag = intents_list[0]

    for intent in intents_json["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand that."


@cl.on_chat_start
async def start():
    await cl.Message(
        content="""
🛒 Welcome to EasyBuy Customer Support!

I can help with:
• Order Tracking
• Delivery Information
• Payment Methods
• Return Policy
• Order Cancellation

How can I assist you today?
"""
    ).send()

@cl.on_message
async def main(message: cl.Message):

    user_input = message.content


    if user_input.upper().startswith("ORD"):
        response = "📦 Your order is currently in transit and will arrive within 2 days."
    else:
        intents_list = predict_class(user_input)
        response = get_response(intents_list, intents)

    await cl.Message(content=response).send()
  

  
