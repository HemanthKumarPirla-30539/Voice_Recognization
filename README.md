# Voice Recognition & Speaker Matching System

A voice-analysis project that identifies whether a target speaker appears within a longer mixed-audio recording. The system combines transcription, audio features, embeddings, and similarity analysis to locate relevant speaker segments.

## Workflow

```text
Target Audio + Mixed Audio
          |
          v
   Audio Processing
          |
          +--> MFCC / Audio Features
          |
          +--> Whisper Transcription
          |
          v
   Speaker Representation
          |
          v
   Similarity Analysis
          |
          v
Speaker Match + Timestamps
          |
          v
   Structured JSON Output
```

## Features

- Target-speaker audio analysis
- Mixed-audio processing
- Whisper-based transcription
- MFCC audio features
- Audio embeddings
- Cosine-similarity based comparison
- Detection of timestamps where the target speaker appears
- Structured JSON output

## Technologies / Concepts

- Python
- Audio processing
- MFCC features
- Whisper
- Audio embeddings
- Cosine similarity
- Speaker matching
- JSON-based results

## Use Cases

The project demonstrates techniques applicable to speaker verification, audio monitoring, content analysis, and other speech-processing workflows.

## Getting Started

Clone the repository and install the dependencies defined by the project. Then provide the required target and mixed-audio inputs according to the current application entry point.

```bash
git clone https://github.com/HemanthKumarPirla-30539/Voice_Recognization.git
cd Voice_Recognization
```

## Important Note

This is a learning and engineering project demonstrating speaker-matching techniques. It should not be treated as a production-grade forensic identification system without additional validation, testing, and safeguards.

## Future Improvements

- Add a dedicated web interface
- Improve speaker embedding models
- Add confidence scoring
- Add automated evaluation datasets
- Improve processing performance for long recordings

## Author

**Hemanth Kumar Pirla**  
Java / Backend Developer | Computer Science Engineering Student
