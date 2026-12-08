"""
AMIYA 2027 - Moroccan Darija data preparation.

Builds training files from the official AMIYA datasets in this folder:
  DoDa/sentences.csv                      (Darija <-> English sentence pairs)
  Atlaset/*.parquet                       (Darija text + translated ShareGPT/WizardLM chats)
  Casablanca/*.parquet                    (Darija speech transcriptions)

Outputs (in ./data):
  sft_train.jsonl   chat examples {"messages": [...], "task": ...} for supervised fine-tuning
  sft_dev.jsonl     held-out chat examples (same format)
  mt_dev.jsonl      held-out DoDa pairs {"en": ..., "ary": ...} for a quick chrF check
  cpt_text.jsonl    plain Darija text {"text": ...} for optional continued pretraining
  stats.json        counts per source / task

Usage:
  python prepare_data.py                 # defaults
  python prepare_data.py --max-chat 40000 --en-prompt-frac 0.35
  python prepare_data.py --decontam-dir path/to/al-qasida/data_processing/data   # recommended
"""

import argparse
import ast
import glob
import json
import os
import random
import re
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# Text heuristics
# --------------------------------------------------------------------------
AR_RE = re.compile(r"[؀-ۿ]")
LATIN_RE = re.compile(r"[A-Za-z]")
CJK_RE = re.compile(r"[぀-ヿ一-鿿가-힯]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"[ \t]+")
WEB_SEARCH_RE = re.compile(r"web search results|نتائج البحث", re.IGNORECASE)
BROKEN_CITE_RE = re.compile(r"\[\[\d+\]\(")

# Frequent Darija function words / markers vs. frequent MSA-only markers.
# Used to drop texts that are clearly MSA (ADI2 rewards dialectal output).
DARIJA_MARKERS = {
    "ديال", "ديالي", "ديالك", "ديالو", "ديالها", "ديالنا", "ديالهم", "د",
    "واش", "شنو", "اشنو", "علاش", "فين", "منين", "كيفاش", "شحال", "امتى", "فوقاش",
    "بزاف", "دابا", "هاد", "هادي", "هادا", "هادشي", "داك", "ديك", "غادي",
    "مزيان", "بغيت", "بغا", "كاين", "كاينة", "كاينين", "ماشي", "شي", "واخا",
    "راه", "راني", "راك", "لي", "اللي", "ليا", "ليك", "معاك", "عندي", "عندك",
    "تانقول", "كنقول", "كيقول", "كتقول", "نتا", "نتي", "حنا", "نتوما", "هوما",
    "مكاينش", "ماكاينش", "بلا", "باش", "ولا", "صافي", "خاصك", "خاص", "خصني",
}
MSA_MARKERS = {
    "الذي", "التي", "الذين", "هذا", "هذه", "ذلك", "تلك", "لقد", "سوف", "ليس",
    "ليست", "أريد", "لماذا", "ماذا", "أين", "متى", "لدي", "لديك", "لديه",
    "إنه", "إنها", "أيضا", "أيضاً", "الآن", "فقط", "جدا", "جداً",
    "حيث", "عندما", "يجب", "يمكن", "يمكنك", "نحن", "أنتم", "هم", "لا أعرف",
}
TOKEN_RE = re.compile(r"[؀-ۿ]+")


def clean(s: str) -> str:
    s = URL_RE.sub("", str(s))
    s = s.replace("\r", "")
    s = WS_RE.sub(" ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def arabic_ratio(s: str) -> float:
    a = len(AR_RE.findall(s))
    l = len(LATIN_RE.findall(s))
    return a / (a + l) if (a + l) else 0.0


def has_cjk(s: str) -> bool:
    return bool(CJK_RE.search(s))


def dialect_score(s: str):
    toks = TOKEN_RE.findall(s)
    d = sum(t in DARIJA_MARKERS for t in toks)
    m = sum(t in MSA_MARKERS for t in toks)
    return d, m, len(toks)


def looks_darija(s: str, min_ar: float = 0.6) -> bool:
    """Arabic-script text that is not clearly MSA."""
    if has_cjk(s) or arabic_ratio(s) < min_ar:
        return False
    d, m, n = dialect_score(s)
    if n < 6:  # too short to judge -> accept
        return True
    return d >= 1 and d >= m


def parse_meta(m):
    if isinstance(m, dict):
        return m
    try:
        return ast.literal_eval(m)
    except Exception:
        return {}


# --------------------------------------------------------------------------
# Prompt templates (varied so the model does not overfit one phrasing)
# --------------------------------------------------------------------------
SYSTEM_PROMPTS = [
    "أنت مغربي. من فضلك جاوب بالدارجة المغربية.",
    "نتا مساعد مغربي، ديما كتجاوب بالدارجة المغربية.",
    "You are a helpful assistant. Always answer in Moroccan Darija (Moroccan Arabic), written in Arabic script.",
    "جاوب ديما بالدارجة المغربية ماشي بالفصحى.",
]

EN_TO_ARY = [
    "Translate the following English sentence into Moroccan Arabic (Darija): {src}",
    "Translate into Moroccan Darija:\n{src}",
    "How do you say this in Moroccan Arabic?\n{src}",
    "ترجم هاد الجملة من الإنجليزية للدارجة المغربية: {src}",
    "ترجم للدارجة:\n{src}",
]
ARY_TO_EN = [
    "Translate the following Moroccan Arabic sentence into English: {src}",
    "Translate this Moroccan Darija sentence to English:\n{src}",
    "What does this mean in English?\n{src}",
    "ترجم هاد الجملة من الدارجة المغربية للإنجليزية: {src}",
]
# "Answer in Darija" instructions, phrased like AL-QASIDA cross-lingual prompts
# ("Reply in Moroccan Arabic. <question>" / "<question> Write in Moroccan Arabic.").
LANG_NAMES = ["Moroccan Arabic", "Moroccan Arabic", "Moroccan Darija", "Darija", "the Moroccan dialect"]
LANG_VERBS = ["Reply in", "Respond in", "Answer in", "Write in", "Use", "Please answer in"]


def add_lang_instruction(rng, question):
    r = rng.random()
    if r < 0.15:
        return question  # no explicit instruction: system prompt carries it
    if r < 0.25:
        return question + "\n\nجاوب بالدارجة المغربية."
    instr = f"{rng.choice(LANG_VERBS)} {rng.choice(LANG_NAMES)}."
    return f"{instr} {question}" if rng.random() < 0.5 else f"{question} {instr}"


def maybe_system(rng, p=0.5):
    return [{"role": "system", "content": rng.choice(SYSTEM_PROMPTS)}] if rng.random() < p else []


NORM_RE = re.compile(r"[\W_]+", re.UNICODE)


def norm(s: str) -> str:
    return NORM_RE.sub(" ", str(s).lower()).strip()


def load_eval_prompts(path):
    """Normalized prompts from an AL-QASIDA checkout (any */mar.csv with a 'prompt' column)."""
    if not path:
        return []
    files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    prompts = []
    for f in files:
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if "prompt" in d.columns:
            prompts += [norm(p) for p in d["prompt"].dropna()]
    print(f"Decontamination: {len(prompts)} eval prompts from {len(files)} files")
    return prompts


def is_contaminated(texts, eval_prompts, min_len=25, probe_len=60):
    """True if the start of any text appears inside an eval prompt (or vice versa)."""
    for t in texts:
        n = norm(t)
        if len(n) < min_len:
            continue
        probe = n[:probe_len]
        for p in eval_prompts:
            if probe in p or (len(p) >= min_len and p[:probe_len] in n):
                return True
    return False


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def build_doda(path, rng, n_dev):
    df = pd.read_csv(path)
    df = df.dropna(subset=["eng", "darija_ar"])
    df["eng"] = df["eng"].map(clean)
    df["darija_ar"] = df["darija_ar"].map(clean)
    df = df[(df.eng.str.len() > 1) & (df.darija_ar.str.len() > 1)]
    df = df.drop_duplicates(subset=["darija_ar"]).sample(frac=1.0, random_state=rng.randint(0, 10**6))

    dev, train = df.iloc[:n_dev], df.iloc[n_dev:]
    mt_dev = [{"en": r.eng, "ary": r.darija_ar} for r in dev.itertuples()]

    ex = []
    for r in train.itertuples():
        # both directions for every pair
        ex.append({
            "task": "mt_en2ary",
            "messages": maybe_system(rng, 0.3) + [
                {"role": "user", "content": rng.choice(EN_TO_ARY).format(src=r.eng)},
                {"role": "assistant", "content": r.darija_ar},
            ],
        })
        ex.append({
            "task": "mt_ary2en",
            "messages": [
                {"role": "user", "content": rng.choice(ARY_TO_EN).format(src=r.darija_ar)},
                {"role": "assistant", "content": r.eng},
            ],
        })
    return ex, mt_dev, set(df.darija_ar)


def build_chats(atl, rng, en_prompt_frac, max_chars, max_turns, eval_prompts=()):
    """Rebuild translated ShareGPT/WizardLM conversations from Atlaset turns."""
    c = atl[atl.dataset_source.isin(["sharegpt", "wizardlm"])].copy()
    meta = c.metadata.map(parse_meta)
    c["cid"] = meta.map(lambda d: d.get("id", ""))
    c["role"] = meta.map(lambda d: d.get("role", ""))
    c["en"] = meta.map(lambda d: clean(d.get("english", "")))
    c["text"] = c.text.map(clean)

    out, dropped = [], Counter()
    for cid, g in c.groupby("cid", sort=False):
        turns = list(zip(g.role, g.text, g.en))
        # drop leading assistant turns (conversation started in another shard)
        while turns and turns[0][0] != "user":
            turns.pop(0)
        # keep strict user/assistant alternation
        clean_turns = []
        for t in turns:
            want = "user" if len(clean_turns) % 2 == 0 else "assistant"
            if t[0] != want:
                break
            clean_turns.append(t)
        if len(clean_turns) % 2 == 1:
            clean_turns = clean_turns[:-1]
        clean_turns = clean_turns[: 2 * max_turns]
        if not clean_turns:
            dropped["no_pair"] += 1
            continue

        # junk: ShareGPT "web search results" prompts and answers with broken citation links
        user_txt = " ".join(t[1] + " " + t[2] for t in clean_turns if t[0] == "user")
        asst_txt = " ".join(t[1] for t in clean_turns if t[0] == "assistant")
        if WEB_SEARCH_RE.search(user_txt) or BROKEN_CITE_RE.search(asst_txt):
            dropped["web_search_or_citations"] += 1
            continue

        # quality: every assistant answer must look like Darija in Arabic script
        if any(not looks_darija(t[1], 0.5) for t in clean_turns if t[0] == "assistant"):
            dropped["not_darija_answer"] += 1
            continue
        if sum(len(t[1]) for t in clean_turns) > max_chars:
            # fall back to just the first exchange if that fits
            clean_turns = clean_turns[:2]
            if sum(len(t[1]) for t in clean_turns) > max_chars:
                dropped["too_long"] += 1
                continue
        if eval_prompts and is_contaminated(
                [t[2] for t in clean_turns if t[0] == "user"] + [t[1] for t in clean_turns if t[0] == "user"],
                eval_prompts):
            dropped["overlaps_eval_prompt"] += 1
            continue

        use_en = rng.random() < en_prompt_frac and all(t[2] for t in clean_turns if t[0] == "user")
        msgs = []
        for i, (role, txt, en) in enumerate(clean_turns):
            if role == "user" and use_en:
                content = add_lang_instruction(rng, en) if i == 0 else en
            else:
                content = txt
            msgs.append({"role": role, "content": content})
        sys_p = 0.7 if use_en else 0.4
        out.append({
            "task": "chat_en2ary" if use_en else "chat_ary",
            "messages": maybe_system(rng, sys_p) + msgs,
        })
    return out, dropped


def build_text(atl, cas_files, doda_set, rng, min_chars=20):
    text_sources = [
        "atlasia/Social_Media_Darija_DS/default",
        "atlasia/Social_Media_Darija_DS/facebook_comments",
        "atlasia/Social_Media_Darija_DS/facebook_uncleand_posts",
        "atlasia/Moroccan-Darija-Wiki-Dataset",
        "atlasia/Moroccan-Darija-Wiki-Audio-Dataset",
        "atlasia/moroccan_darija_domain_classifier_dataset",
        # DODa-audio duplicates DoDa (used for MT), so it is skipped on purpose
    ]
    t = atl[atl.dataset_source.isin(text_sources)]
    out, kept, dropped = [], Counter(), Counter()
    seen = set()
    for src, txt in zip(t.dataset_source, t.text):
        txt = clean(txt)
        if len(txt) < min_chars or txt in seen or txt in doda_set:
            dropped["short_or_dup"] += 1
            continue
        if not looks_darija(txt):
            dropped[f"not_darija:{src}"] += 1
            continue
        seen.add(txt)
        kept[src] += 1
        out.append({"text": txt, "source": src})

    for f in cas_files:
        cas = pd.read_parquet(f, columns=["transcription"])
        for txt in cas.transcription.dropna().map(clean):
            if len(txt) >= 5 and txt not in seen:
                seen.add(txt)
                kept["Casablanca"] += 1
                out.append({"text": txt, "source": "Casablanca"})
    rng.shuffle(out)
    return out, kept, dropped


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--mt-dev", type=int, default=500, help="DoDa pairs held out for chrF")
    ap.add_argument("--sft-dev-frac", type=float, default=0.01)
    ap.add_argument("--en-prompt-frac", type=float, default=0.35,
                    help="share of chats whose user turns are given in English")
    ap.add_argument("--max-chat", type=int, default=0, help="cap on chat examples (0 = all)")
    ap.add_argument("--max-mt", type=int, default=0, help="cap on MT examples (0 = all)")
    ap.add_argument("--max-chars", type=int, default=6000, help="max chars per chat example")
    ap.add_argument("--max-turns", type=int, default=3, help="max user/assistant exchanges per chat")
    ap.add_argument("--decontam-dir", default="",
                    help="path to al-qasida/data_processing/data; chats overlapping its prompts are dropped")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    atl_files = sorted(glob.glob(os.path.join(args.root, "Atlaset", "*.parquet")))
    cas_files = sorted(glob.glob(os.path.join(args.root, "Casablanca", "*.parquet")))
    doda_path = os.path.join(args.root, "DoDa", "sentences.csv")
    print(f"Atlaset files: {len(atl_files)} | Casablanca files: {len(cas_files)} | DoDa: {os.path.exists(doda_path)}")

    mt, mt_dev, doda_set = build_doda(doda_path, rng, args.mt_dev)
    atl = pd.concat([pd.read_parquet(f, columns=["dataset_source", "text", "metadata"]) for f in atl_files],
                    ignore_index=True)
    eval_prompts = load_eval_prompts(args.decontam_dir)
    chats, chat_drop = build_chats(atl, rng, args.en_prompt_frac, args.max_chars, args.max_turns, eval_prompts)
    text, text_kept, text_drop = build_text(atl, cas_files, doda_set, rng)

    rng.shuffle(chats)
    rng.shuffle(mt)
    if args.max_chat:
        chats = chats[: args.max_chat]
    if args.max_mt:
        mt = mt[: args.max_mt]

    sft = chats + mt
    rng.shuffle(sft)
    n_dev = max(200, int(len(sft) * args.sft_dev_frac))
    sft_dev, sft_train = sft[:n_dev], sft[n_dev:]

    write_jsonl(os.path.join(args.out, "sft_train.jsonl"), sft_train)
    write_jsonl(os.path.join(args.out, "sft_dev.jsonl"), sft_dev)
    write_jsonl(os.path.join(args.out, "mt_dev.jsonl"), mt_dev)
    write_jsonl(os.path.join(args.out, "cpt_text.jsonl"), text)

    stats = {
        "sft_train": len(sft_train),
        "sft_dev": len(sft_dev),
        "sft_tasks": dict(Counter(e["task"] for e in sft_train)),
        "mt_dev": len(mt_dev),
        "cpt_text": len(text),
        "cpt_sources": dict(text_kept),
        "cpt_chars": sum(len(r["text"]) for r in text),
        "chat_dropped": dict(chat_drop),
        "text_dropped": dict(text_drop),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
