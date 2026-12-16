# AI Tutor experiments

## Gemma 31B: next 30 transcripts

The [Gemma full-human-history evaluation handoff](gemma31b_eval_next30/README.md)
contains the V3 tutoring policy, Tick materials, the 30 selected source transcript
workbooks, and portable input-preparation, ICL/SFT-generation and Excel-export scripts.
It covers screenshot rows 34–63: 753 matched turns and 1,506 expected model responses.

**The trained Gemma SFT adapter weights are not included yet.** Their server source
and explicit missing status are recorded in
[model_artifacts.json](gemma31b_eval_next30/model_artifacts.json).
ICL can run once the separately obtained base model is available; SFT additionally
requires the actual trained adapter. No new 30-transcript generation is claimed
complete by this upload.

## Original Gemini evaluation

This repository contains the Gemini tutor prompts and transcript-replay code
used to compare two prompting conditions:

- **V0**: a minimal Cambridge supervision tutor instruction.
- **V3**: an explicit tutoring policy covering accuracy checks, targeted
  correction, graduated support, grounded reasoning, mastery checks, and
  concise responses.

The replay runner supports 1, 5, or 10 preceding speaker utterances. Each test
case starts a fresh Gemini chat, includes the annotated tick material, retains
fillers and short turns, and excludes the target human demonstrator reply from
the model input. The human reply is copied to the result file only as a later
evaluation reference.

## Repository contents

- `prompts.py`: complete V0 and V3 system prompts.
- `tutor.py`: Vertex AI client setup, tick loading, and chat construction.
- `chat.py`: interactive command-line tutor.
- `replay.py`: matched transcript-replay runner.
- `ticks.example.json`: example tick-to-PDF catalogue.

The original Gemini demo does not include course PDFs, coded transcripts,
credentials, or generated responses. The separate Gemma handoff directory now
contains the 30 source transcripts and Tick text materials explicitly requested
for this repository. Credentials and generated evaluation outputs remain excluded.

## Requirements

- Python 3.11 or later
- Google Cloud CLI with Application Default Credentials
- A Google Cloud project with Vertex AI access
- Poppler (`pdftotext`) for extracting text from tick PDFs

Create an environment and install the Python dependency:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Authenticate and select the project used for Vertex AI:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="global"
```

The default model is `gemini-3-flash-preview`. Override it when required:

```bash
export GEMINI_MODEL="gemini-3-flash-preview"
```

## Tick materials

Copy `ticks.example.json` to a configuration file if different filenames are
needed, then place the corresponding PDFs in a local `ticks/` directory. PDFs
under that directory are ignored by Git.

## Interactive use

Run V3 on Tick 3:

```bash
python chat.py --prompt v3 --tick 3
```

Run the minimal V0 condition:

```bash
python chat.py --prompt v0 --tick 3
```

Use `--ticks-dir` and `--catalog` to select other local paths.

## Matched transcript replay

The input JSON must contain a `rows` array. Each row needs the student turn,
human reference, tick metadata, and `one_context`, `five_context`, and
`ten_context` arrays. Context entries use this structure:

```json
{"speaker": "Student", "content": "Example utterance"}
```

Run V3 with five preceding speaker utterances:

```bash
python replay.py \
  --input data/matched_cases.json \
  --output results/v3_5.json \
  --prompt v3 \
  --context-utterances 5
```

Run V0 with one preceding speaker utterance:

```bash
python replay.py \
  --input data/matched_cases.json \
  --output results/v0_1.json \
  --prompt v0 \
  --context-utterances 1
```

The runner records the model response, latency, token counts, finish reason,
and API errors. It retries a failed request up to three times and writes the
output after every case.

## Experimental controls

For a fair comparison:

1. Use the same matched student turns for every condition.
2. Keep the model, temperature, tick material, and output-token limit fixed.
3. Change only the prompt version or context length named by the condition.
4. Do not place the target human reply in the Gemini input.
5. Retain noise and fillers consistently across conditions.
6. Evaluate all candidate replies against the same dialogue evidence and tick.


