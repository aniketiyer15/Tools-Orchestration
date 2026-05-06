---
name: medivlm_asr
version: "1.0.0"
display_name: "MediVLM Medical ASR"
summary: "Transcribe a medical audio file with MedASR and save both raw and formatted transcript outputs"
category: utility

inputs:
  - name: audio_path
    type: file
    description: "Path to an audio file such as wav, mp3, or m4a"
    required: true
  - name: output_dir
    type: directory
    description: "Directory where the transcript outputs will be written"
    required: false
    default: "./output"
  - name: chunk_length_s
    type: integer
    description: "Chunk size in seconds for ASR inference"
    required: false
    default: "20"
  - name: stride_length_s
    type: integer
    description: "Stride overlap in seconds for ASR inference"
    required: false
    default: "2"

outputs:
  - name: output_dir
    type: directory
    format: txt,json
    description: "Directory containing raw_transcript.txt, formatted_report.txt, and result.json"

runtime:
  type: local
  python: "3.11"
  gpu_required: false
  estimated_runtime_minutes: 5

steps:
  - name: run
    command: "python ${TOOL_DIR}/medivlm_asr.py --audio_path ${audio_path} --output_dir ${output.output_dir} --chunk_length_s ${chunk_length_s} --stride_length_s ${stride_length_s}"

depends_on: []
pipeline_hints:
  typical_predecessors: []
  typical_successors: []
---

# MediVLM Medical ASR

Wraps MedASR into a Tool-Orchestration plugin for medical dictation transcription.

The tool:
- runs Hugging Face MedASR on an input audio file
- saves the raw transcript
- saves a lightly formatted report-oriented transcript

## Detailed Usage

### Parameters
- `--audio_path`: Path to an audio file (required)
- `--output_dir`: Directory where transcript outputs will be written
- `--chunk_length_s`: Chunk size for streaming inference
- `--stride_length_s`: Overlap between chunks

### Example
```bash
python medivlm_asr.py --audio_path /data/audio/report.wav --output_dir /tmp/medivlm_asr
```
