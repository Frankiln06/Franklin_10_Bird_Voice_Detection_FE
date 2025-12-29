from tensorflow.keras.models import load_model
from lib_file import lib_path
import pickle
import numpy as np
import os
import librosa



class_labels = [
    'Acrocephalus',
    'Bubo',
    'Caprimulgus',
    'Cardinalis',
    'Emberiza',
    'Ficedula',
    'Glaucidium',
    'Hippolais',
    'Melodia',
    'Polyglottos'
]

model = load_model("models/ArtificialNeuralNetwork_model.h5")


with open(file="models/Scaler.pkl", mode="rb") as file:
    scaler = pickle.load(file=file)


def audio_to_signal(path):
    y, sr = librosa.load(path, mono=True, duration=30)
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    rmse = librosa.feature.rms(y=y)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    to_append = f'{np.mean(chroma_stft)} {np.mean(rmse)} {np.mean(spec_cent)} {np.mean(spec_bw)} {np.mean(rolloff)} {np.mean(zcr)}'
    for e in mfcc:
        to_append += f' {np.mean(e)}'

    return to_append.split()


# user_input_path = "user_input/Bubo (3).wav"


def modelPredict(user_input_path):
    input_data = audio_to_signal(user_input_path)
    input_data = [float(x) for x in input_data]

    input_data = np.array([input_data])
    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data, verbose=1)

    class_label = np.argmax(prediction)
    class_name = class_labels[class_label]
    probability = prediction[0][class_label] * 100

    probability_formatted = "{:.2f}%".format(probability)

    print(class_label)
    print(class_name)
    print(probability)

    return class_name, probability_formatted
