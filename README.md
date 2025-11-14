Voice Recognition & Matching System

This project detects whether a specific target speaker’s voice appears inside a long mixture audio file.
It uses audio embeddings, MFCC features, and Whisper transcription to:

-> Transcribe the target audio
-> Transcribe the mixture audio
-> Compare both voices using cosine similarity
-> Detect the exact timestamps where the target speaker appears
-> Generate a structured JSON output

The system is useful for speaker verification, audio monitoring, forensics, and content analysis.
