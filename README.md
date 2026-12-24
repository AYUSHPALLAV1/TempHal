---
title: TempHal
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.9.1"
app_file: app.py
python_version: "3.11"
pinned: false
---

# TempHal — Temporal Hallucination Attribution

[Space deployment target](https://huggingface.co/spaces/ayushpallav1/TempHal)

A system that detects and grounds **temporal hallucinations** in LLM responses.

## What it does

1. Takes a factual question → generates a Gemini response
2. Extracts claims using spaCy NER + dependency parsing
3. Classifies each claim as **stable / volatile / uncertain** using a fine-tuned DistilBERT
4. Probes uncertainty via PEGASUS paraphrasing + BERTScore semantic consistency
5. Retrieves Wikipedia evidence for high-risk claims and grounds them with Gemini
6. Displays an interactive breakdown in Gradio

## Setup (Local)

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env   # add your GEMINI_API_KEY
python app.py
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | ✅ Yes | Google Gemini API key |
| `HF_TOKEN` | Optional | HuggingFace token (faster downloads) |

## Architecture

```
Query → Gemini → Claims (spaCy) → Classifier (DistilBERT)
                                         ↓
                              Uncertain/Volatile claims
                                         ↓
                              Paraphrase (PEGASUS) → BERTScore → Uncertainty
                                         ↓ (high risk)
                              Retrieve (Wikipedia/DDG) → Ground (Gemini)
                                         ↓
                              Highlighted output + scores
```

## Reproduce the split audit

Run `python -m unittest test_split_claims` and `python split_claims.py temphal.db clean.db` against a local claims database. The destination must be new. The output contains claims only. Keep the original and retrain with the corrected split before evaluating.

In one local snapshot, 56 normalized claims appeared in multiple partitions, including 24 shared by training and test. After removing duplicates and conflicting labels and applying class caps, 1,599 of 1,711 rows remained with zero normalized overlaps. Case folding and whitespace normalization cannot detect paraphrases. The snapshot is local and counts may change on fresh collection.

Stable, volatile and uncertain describe temporal behavior. They do not certify factual accuracy. Evaluate on dated references, report per-class recall, calibration and cold and warm p50/p95 latency. The partition audit alone says nothing about answer quality.

## Startup checklist

After installing dependencies you can open the interface with `python app.py` even before training. The setup screen explains what is missing and will not send questions or create an empty training database. Use GEMINI_MODEL to select a model available to your account. Quota errors now stop promptly. Successful requests can still take time because uncertainty probing makes multiple calls.

## Local setup on Windows

Use a fresh clone, Python 3.11 and PowerShell. The classifier, database and Gemini credentials are not bundled.

```powershell
git clone https://github.com/AYUSHPALLAV1/TempHal.git
cd TempHal
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest test_split_claims
.\.venv\Scripts\python -m spacy download en_core_web_sm
.\.venv\Scripts\python phase1_data_collection.py
.\.venv\Scripts\python train_classifier.py
```

Collection needs internet access to Wikidata and external datasets. It refuses to overwrite temphal.db. If an earlier run exists, keep it in a separate folder before rebuilding. Training downloads DistilBERT and creates outputs/classifier. Allow extra time on CPU.

Set GEMINI_API_KEY in your local environment only. Check the provider model in config.yaml against the models available to your account. Then run `.\.venv\Scripts\python app.py` and open http://127.0.0.1:7860. Local runs default to loopback. Set GRADIO_SERVER_NAME explicitly for a remote deployment. A fresh launch may download additional NLP models. The split tests do not require a key or a GPU.

## Publish a reviewed build

1. Run `python publish_space.py` to check the runtime manifest without uploading. The manifest omits local data, model weights and environment files.
2. Use an existing Gradio Space at `ayushpallav1/TempHal`. Prefer private access until cost controls and live behavior have been checked. The workflow does not create Spaces or modify visibility.
3. In the Space settings, set GEMINI_API_KEY as a secret. Set GEMINI_MODEL to a model enabled for your account. To fetch a trained classifier, set TEMPHAL_CLASSIFIER_REPO to the model repository ID and optionally TEMPHAL_CLASSIFIER_REVISION to a reviewed commit. For private weights, configure HF_TOKEN as a fine-grained read-only secret restricted to the model. The repository needs a safetensors checkpoint, configuration with the three temporal labels and tokenizer files.
4. In GitHub settings, create the environment `space-deploy`, restrict deployment to main and add HF_SPACE_WRITE as an environment secret. Use a separate token limited to writing this Space. Do not store the Gemini key or classifier token in GitHub for this workflow.
5. From Actions, choose Publish TempHal Space on main and confirm the destination. A release updates only the listed files in the existing Space. It does not remove old files or install secrets. Verify the Space build before sharing it. A setup message indicates missing prerequisites, not completed inference.

A query can trigger several provider calls and external searches. Use only public test questions and set provider quotas before inviting others.
