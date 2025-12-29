import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pickle
from tensorflow.keras.models import load_model
import librosa

os.chdir(r'C:\Users\sowmyas\OneDrive - Vemana Institute Of Technology\Desktop\Sahana_10_Bird_Voice_Detection_FE')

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

ann_model = load_model('models/ArtificialNeuralNetwork_model.h5')
with open('models/Scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('models/RidgeClassifier_model.pkl', 'rb') as f:
    ridge_model = pickle.load(f)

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

def predict_ann(features):
    scaled = scaler.transform(features)
    preds = ann_model.predict(scaled, verbose=0)
    pred_labels = [class_labels[np.argmax(p)] for p in preds]
    return pred_labels

def predict_ridge(features):
    scaled = scaler.transform(features)
    preds = ridge_model.predict(scaled)
    return preds

def load_test_data():
    true_labels = []
    features = []
    for label in class_labels:
        for i in range(1, 6):
            file_path = f'user_input/{label} ({i}).wav'
            if os.path.exists(file_path):
                feature = audio_to_signal(file_path)
                features.append([float(x) for x in feature])
                true_labels.append(label)
    return np.array(features), np.array(true_labels)

def plot_confusion_matrix(cm, labels, title, filename):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'static/graphs/{filename}')
    plt.close()

def plot_classification_report(report, labels, title, filename):
    lines = report.split('\n')
    data = []
    for line in lines[2:-5]:
        if line.strip():
            row = line.split()
            if len(row) >= 5:
                data.append(row[:5])

    df = pd.DataFrame(data, columns=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'])
    df.set_index('Class', inplace=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis='off'
    table = ax.table(cellText=df.values, colLabels=df.columns, rowLabels=df.index, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    plt.title(title)
    plt.savefig(f'static/graphs/{filename}')
    plt.close()

# Create directories if they don't exist
os.makedirs('static/graphs', exist_ok=True)
os.makedirs('static/reports', exist_ok=True)

features, true_labels = load_test_data()
print(f'Loaded {len(features)} samples')

ann_preds = predict_ann(features)
ann_cm = confusion_matrix(true_labels, ann_preds, labels=class_labels)
ann_report = classification_report(true_labels, ann_preds, labels=class_labels, target_names=class_labels)

ridge_preds = predict_ridge(features)
ridge_cm = confusion_matrix(true_labels, ridge_preds, labels=class_labels)
ridge_report = classification_report(true_labels, ridge_preds, labels=class_labels, target_names=class_labels)

print('ANN Report:')
print(ann_report)
print('Ridge Report:')
print(ridge_report)

plot_confusion_matrix(ann_cm, class_labels, 'ANN Confusion Matrix', 'a_cm.png')
plot_confusion_matrix(ridge_cm, class_labels, 'Ridge Confusion Matrix', 'r_cm.png')

print('Reports generated successfully!')

# Save reports to text files
with open('static/reports/ann_report.txt', 'w') as f:
    f.write('ANN Report:\n')
    f.write(ann_report)

with open('static/reports/ridge_report.txt', 'w') as f:
    f.write('Ridge Report:\n')
    f.write(ridge_report)

print('Reports saved to static/reports/')
