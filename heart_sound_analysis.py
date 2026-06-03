import librosa
import numpy as np
import pandas as pd
import os
from scipy.stats import f_oneway

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
audio_folder = os.path.join(BASE_DIR, "data", "wav_files")

print("BASE_DIR:", BASE_DIR)
print("AUDIO FOLDER:", audio_folder)
print("EXISTS?", os.path.exists(audio_folder))

def extract_mfcc_features(audio, sr, n_mfcc=13):

    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)

    features = {}

    for i in range(n_mfcc):
        features[f"mfcc_{i+1}_mean"] = mfcc_mean[i]
        features[f"mfcc_{i+1}_std"] = mfcc_std[i]

    return features

def extract_basic_features(audio, sr):

    return {
        "duration": len(audio) / sr,
        "mean_amp": np.mean(np.abs(audio)),
        "std_amp": np.std(audio),
        "max_amp": np.max(np.abs(audio)),
        "energy": np.mean(audio**2)
    }


rows = []

for filename in os.listdir(audio_folder):
    if filename.endswith(".wav"):

        file_path = os.path.join(audio_folder, filename)

        try:
            audio, sr = librosa.load(file_path)

            basic_features = extract_basic_features(audio, sr)
            mfcc_features = extract_mfcc_features(audio, sr)

            rows.append({
                "file": filename,
                "path": file_path,
                "sr": sr,
                **basic_features,
                **mfcc_features
            })

        except Exception as e:
            print("Failed:", filename, e)
            continue

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
metadata = pd.read_csv(os.path.join(BASE_DIR,"data", "ProjectHeartsoundsUCI.csv"))
metadata["file"] = metadata["Heart Sound ID"] + ".wav"

df = pd.DataFrame(rows)
print(df.head())
print(df.columns)

df = df.merge(metadata, on="file")
df = df.rename(columns={
    "energy_x": "energy",
    "mean_amp_x": "mean_amp",
    "std_amp_x": "std_amp",
    "max_amp_x": "max_amp",
    "duration_x": "duration",
    "sr_x": "sr"
})
df = df.rename(columns={"Heart Sound Type": "HeartSound"})
df = df.drop(columns=[col for col in df.columns if col.endswith("_y")])
df["path"] = df["path"].apply(lambda x: os.path.basename(x))
df = df.drop(columns=["path"])
print(df)
df.to_csv("ProjectHeartsoundsUCI.csv", index=False)

print(df["HeartSound"].value_counts())

grouped = df.groupby("HeartSound").mean(numeric_only=True)
print(grouped)

print(grouped.sort_values("energy"))
import seaborn as sns
import matplotlib.pyplot as plt

fig1=plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="HeartSound", y="energy")
plt.xticks(rotation=45)

fig2=plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="HeartSound", y="mean_amp")
plt.xticks(rotation=45)

fig3=plt.figure(figsize=(10,6))
sns.boxplot(data=df, x="HeartSound", y="max_amp")
plt.xticks(rotation=45)

example_file = os.path.join(audio_folder, os.listdir(audio_folder)[0])
audio, sr = librosa.load(example_file)
mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

fig4=plt.figure(figsize=(10, 4))
librosa.display.specshow(mfccs, x_axis="time", sr=sr)

plt.colorbar()
plt.title("MFCC Heatmap (Heart Sound)")
plt.tight_layout()

corr = df.corr(numeric_only=True)

fig5=plt.figure(figsize=(12,10))
sns.heatmap(corr, cmap="coolwarm", center=0)


features = [
    "energy",
    "mean_amp",
    "std_amp",
    "max_amp"
]

results = []

for feature in features:

    groups = [
        g[feature].dropna().values
        for _, g in df.groupby("HeartSound")
    ]

    groups = [g for g in groups if len(g) > 1]

    F, p = f_oneway(*groups)

    results.append([feature, F, p])

anova_df = pd.DataFrame(results, columns=["feature", "F", "p"])
print(anova_df.sort_values("p"))
corr = df.corr(numeric_only=True)

corr_pairs = corr.unstack()
corr_pairs = corr_pairs[corr_pairs != 1]
corr_pairs = corr_pairs.drop_duplicates()
top5 = corr_pairs.sort_values(ascending=False).head(5)
print(top5)
bottom5 = corr_pairs.sort_values().head(5)
print(bottom5)

plt.show()
plt.close("all")

