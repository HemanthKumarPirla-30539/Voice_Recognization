import os
import json
import numpy as np
import librosa
import whisper

INPUT_FOLDER = "inputs"
OUTPUT_FOLDER = "outputs"
TARGET_FILE = os.path.join(INPUT_FOLDER, "target_audio.wav")
MIXTURE_FILE = os.path.join(INPUT_FOLDER, "mixture_audio.wav")
OUTPUT_JSON = os.path.join(OUTPUT_FOLDER, "voice_detection.json")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

model = whisper.load_model("base")

def embedding_from_audio(y, sr, n_mfcc=20):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    emb = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    return emb

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def transcribe_audio(path):
    result = model.transcribe(path)
    return result["text"], result.get("segments", [])

def detect_target_in_mixture(target_file, mixture_file, sim_threshold=0.72):
    # Transcribe target
    target_text, target_segments = transcribe_audio(target_file)
    target_y, sr = librosa.load(target_file, sr=16000, mono=True)
    target_emb = embedding_from_audio(target_y, sr)
    target_duration = [0.0, round(len(target_y)/sr, 2)]

    # Transcribe mixture
    mixture_text, mixture_segments = transcribe_audio(mixture_file)

    # Compute embeddings for mixture segments
    mixture_embeddings = []
    y_mix, sr_mix = librosa.load(mixture_file, sr=16000, mono=True)
    for seg in mixture_segments:
        start_sample = int(seg["start"] * sr_mix)
        end_sample = int(seg["end"] * sr_mix)
        audio_seg = y_mix[start_sample:end_sample]
        emb = embedding_from_audio(audio_seg, sr_mix)
        mixture_embeddings.append({
            "text": seg["text"],
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "embedding": emb
        })

    # Match target against mixture segments
    matches = []
    for m in mixture_embeddings:
        sim = cosine_sim(target_emb, m["embedding"])
        if sim >= sim_threshold:
            matches.append({
                "target_audio": {"text": target_text, "duration": target_duration},
                "mixture_audio": {"text": m["text"], "duration": [m["start"], m["end"]]},
                "matched_duration": [m["start"], m["end"]],
                "similarity": round(sim, 3)
            })

    # Save clean JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2, ensure_ascii=False)

    return matches

# === Main Execution ===
if __name__ == "__main__":
    results = detect_target_in_mixture(TARGET_FILE, MIXTURE_FILE)
    print(f"✅ Results saved to {OUTPUT_JSON}")
    for m in results:
        print(json.dumps(m, indent=2, ensure_ascii=False))
