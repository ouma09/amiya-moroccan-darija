# AMIYA 2027 – Moroccan Darija

Fine-tuning an LLM for Moroccan Darija for the [VarDial 2027 AMIYA shared task](https://aclsigvar.org/vardial2027/shared-task).
Target: **Track 1** (closed data, ≤10B params). DoDa, Atlaset and Casablanca are all on the official training-data list.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Builds the training files in `data/` from `DoDa/`, `Atlaset/`, `Casablanca/` (runs locally, CPU only) |
| `amiya_train_kaggle.ipynb` | QLoRA fine-tuning with Unsloth on Kaggle (T4), quick base-vs-tuned comparison, chrF++ check, saves merged model |
| `amiya_eval_kaggle.ipynb` | Official AL-QASIDA dev benchmark for `mar` (ADI2 dialect fidelity etc.), tuned vs base |
| `data/` | Output of `prepare_data.py` (upload this folder to Kaggle as a dataset) |

## Workflow

1. **Prepare data** (already done once; rerun after adding more Atlaset shards):
   ```
   python prepare_data.py --decontam-dir path/to/al-qasida/data_processing/data
   ```
   `--decontam-dir` drops training chats that overlap the AL-QASIDA dev prompts (clone https://github.com/JHU-CLSP/al-qasida).
2. **Upload `data/`** to Kaggle → *Datasets → New dataset* (e.g. `amiya-darija-sft`).
3. **Train**: import `amiya_train_kaggle.ipynb` to Kaggle, attach the dataset, GPU T4 x2, Internet on, run all.
   Smoke-test first with the 3B model and `MAX_TRAIN_EXAMPLES = 2000`.
4. **Evaluate**: import `amiya_eval_kaggle.ipynb` in a new session, set `MODEL` to the merged model (HF repo or attached output), run all.

## What's in the training data (current run)

| Task | Examples | Source |
|---|---|---|
| `chat_ary` – Darija prompt → Darija answer | ~15.9k | Atlaset (translated ShareGPT/WizardLM) |
| `chat_en2ary` – English prompt + "reply in Moroccan Arabic" → Darija answer | ~8.2k | Atlaset (English originals from metadata) |
| `mt_en2ary` / `mt_ary2en` – translation | ~46.9k each | DoDa |
| `cpt_text.jsonl` – plain Darija text (optional stage 1) | ~92.7k texts / 16M chars | Atlaset social media, wiki, domain-classifier; Casablanca |

Filters: non-Arabic-script / CJK text removed; texts that look like MSA (MSA markers ≥ Darija markers) removed; DoDa sentences deduplicated against Atlaset's DODa-audio copy; 500 DoDa pairs held out in `mt_dev.jsonl`.

## Open items

- **Register by 15 Dec 2026**: https://docs.google.com/forms/d/e/1FAIpQLSdbGs92eO605z-ELSiQPOkvxpiVJyMbI1fWcOwQr5r8555zsA/viewform
- Only **1 of 5 Atlaset shards** is here. The other shards add more chats (and complete conversations split across shards). Download the rest from `atlasia/Atlaset` on Hugging Face, put them in `Atlaset/` and rerun `prepare_data.py`.
- **Ask the organizers** (amiyasharedtask@gmail.com): the official list counts ~190k Atlaset rows, but one shard has 234k. Does all of Atlaset count, including its translated ShareGPT/WizardLM chats? (AMIYA dev data also uses ShareGPT subsets.)
- **Ask the organizers** whether Qwen2.5 counts as "fully open" for the closed tracks; otherwise use Llama-3.1-8B-Instruct (the baseline model).
- **No MSA data for Moroccan yet** → DA↔MSA translation will be weak. Request MADAR (disclosure form at https://camel.abudhabi.nyu.edu/madar-parallel-corpus/; never use the corpus-6-test-corpus-26-test split).
- Test prompts arrive 1 Jan 2027; outputs due 8 Jan; paper due 15 Jan.
