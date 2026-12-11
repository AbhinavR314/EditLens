"""Pre-plan every participant slot for the human-paraphrase study, then fill slots as people sign up.

Each slot gets 3 human_written + 3 ai_generated texts. Texts come in human/AI pairs (same
source_id; the AI text is a "synthetic mirror" of the human one), and the two halves of a pair
always go to different slots. Slots sit in rings of 3:

    slot A: human halves of set 1 + AI halves of set 2      (a set = 3 pairs)
    slot B: human halves of set 2 + AI halves of set 3
    slot C: human halves of set 3 + AI halves of set 1

Rings are grouped into blocks of --block_rings (default 5) rings, and each block is balanced
across source x generator on its own. Slots are filled in order (P001, P002, ...), so however
many rings end up filled, the filled set is at most one block away from balanced.

Items 1-4 on every sheet are 2 human + 2 AI (participants may stop after 4); items 5-6 are the
remaining 1 + 1. Markdown is stripped from every text before it is shown.

Usage:
    # once: plan all slots and write every sheet
    python scripts/study/assign_slots.py plan
    # rebuild sheets from the existing plan (no redraw), e.g. after changing the sheet layout
    python scripts/study/assign_slots.py plan --rewrite_sheets
    # whenever new sign-ups arrive (rerun on the full form export; known emails are skipped)
    python scripts/study/assign_slots.py enroll --signups form_export.csv
    # at the end: friends fill the remaining empty slots
    python scripts/study/assign_slots.py enroll --signups friends.csv --filled_by friend
    # every pair in the pool (both halves, markdown stripped), e.g. for AI paraphrasing as
    # inverse-model training data; the texts assigned to humans are flagged and listed first
    python scripts/study/assign_slots.py export_pool

Outputs (in --out_dir, default outputs/study/, gitignored):
    assignments.csv        the plan: one row per slot x text
    sheets/P001.xlsx ...   one file per slot: A1 "original texts" with the 6 texts in A2:A7
                           (in item order), B1 "paraphrases" for participants to fill in
    all_texts.csv / _arrow every planned text as shown (markdown stripped; raw_text = original),
                           for inference.py (baseline scores) and paraphrase.py --input
    text_ids.txt           every planned text_id, for paraphrase.py --text_ids
    roster.csv             slot_id, name, email, filled_by  (PRIVATE: only file with personal info)
    pool_texts.csv / _arrow, pool_text_ids.txt   (export_pool) both halves of every pair in the pool
"""

import argparse
import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from strip_markdown import has_markdown, strip_markdown

ROSTER_COLS = ["slot_id", "name", "email", "filled_by"]
PLAN_COLS = ["slot_id", "block", "ring", "position", "item", "text_id", "pair_id",
             "text_type", "source", "pair_model", "had_markdown", "words"]
# Detector scores in test.csv were computed on the raw (markdown) text, so they don't carry over.
LABEL_SCORE_COLS = {"cosine_score", "soft_ngrams_score"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default="outputs/study")
    sub = p.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Draw pairs, build rings, write sheets (once)")
    plan.add_argument("--n_slots", type=int, default=99, help="Total participant slots (multiple of ring_size)")
    plan.add_argument("--ring_size", type=int, default=3)
    plan.add_argument("--per_type", type=int, default=3, help="Human (and AI) texts per slot")
    plan.add_argument("--required", type=int, default=4,
                      help="Items people must do before they may stop; the first this-many items are "
                           "half human, half AI (must be even, <= 2 * per_type)")
    plan.add_argument("--block_rings", type=int, default=5, help="Rings per balanced block")
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--input", default="data/test.csv")
    plan.add_argument("--exclude_sources", nargs="*", default=["enron"])
    plan.add_argument("--rewrite_sheets", action="store_true",
                      help="Rebuild sheets and text files from the existing plan without redrawing")

    enroll = sub.add_parser("enroll", help="Give new sign-ups the next free slots")
    enroll.add_argument("--signups", required=True, help="CSV with an email column (e.g. Google Form export)")
    enroll.add_argument("--filled_by", default="participant", help="Tag for these people, e.g. 'friend'")

    pool = sub.add_parser("export_pool", help="Write both halves of every pair in the pool, stripped")
    pool.add_argument("--input", default="data/test.csv")
    pool.add_argument("--exclude_sources", nargs="*", default=["enron"])

    args = p.parse_args()
    if args.command == "plan":
        if args.required % 2 or not 0 < args.required <= 2 * args.per_type:
            p.error("--required must be even and between 2 and 2 * --per_type")
        if args.n_slots % args.ring_size:
            p.error("--n_slots must be a multiple of --ring_size")
    return args


# ---------------------------------------------------------------- data

def load_source(path, exclude_sources):
    """test.csv minus excluded sources and the few text_ids that appear on more than one row
    (a handful of docs are listed twice), so every text_id names exactly one text."""
    df = pd.read_csv(path)
    df = df[~df["source"].isin(exclude_sources)]
    return df[~df["text_id"].duplicated(keep=False)]


def load_pairs(df):
    """Human docs joined to their ai_generated mirror (same source_id)."""
    human = df[df["text_type"] == "human_written"].drop_duplicates("source_id")
    ai = df[df["text_type"] == "ai_generated"].drop_duplicates("source_id")
    pairs = human.merge(ai, on="source_id", suffixes=("_h", "_a"))
    pairs = pairs[pairs["source_h"] == pairs["source_a"]]
    return pairs.sort_values("source_id").reset_index(drop=True)


def draw_pairs(pairs, n, rng):
    """n pairs, as equal as possible across source x generator cells.

    Every cell gets n // n_cells pairs. The remainder goes to cells (source[k % S], model[k % M])
    for k = 0, 1, ... over randomly ordered sources and models, so source totals differ by at
    most 1 and model totals differ by at most 1.
    """
    sources = list(rng.permutation(sorted(pairs["source_h"].unique())))
    models = list(rng.permutation(sorted(pairs["model_a"].unique())))
    quota = {(s, m): n // (len(sources) * len(models)) for s in sources for m in models}
    for k in range(n % len(quota)):
        quota[(sources[k % len(sources)], models[k % len(models)])] += 1
    picked = []
    for (s, m), q in sorted(quota.items()):
        pool = pairs[(pairs["source_h"] == s) & (pairs["model_a"] == m)]
        if len(pool) < q:
            raise SystemExit(f"Only {len(pool)} pairs left for {s} x {m}, need {q}")
        picked.append(pool.iloc[rng.choice(len(pool), q, replace=False)])
    drawn = pd.concat(picked)
    return drawn.iloc[rng.permutation(len(drawn))].reset_index(drop=True)


# ---------------------------------------------------------------- plan

def build_plan(args, source):
    rng = np.random.default_rng(args.seed)
    pairs = load_pairs(source)
    n_rings = args.n_slots // args.ring_size
    pairs_per_ring = args.ring_size * args.per_type
    k_req = args.required // 2
    rows, ring = [], 0
    for block, start in enumerate(range(0, n_rings, args.block_rings), 1):
        block_rings = min(args.block_rings, n_rings - start)
        drawn = draw_pairs(pairs, block_rings * pairs_per_ring, rng)
        pairs = pairs[~pairs["source_id"].isin(drawn["source_id"])]  # no reuse across blocks
        for r in range(block_rings):
            ring += 1
            ring_pairs = drawn.iloc[r * pairs_per_ring:(r + 1) * pairs_per_ring]
            sets = [ring_pairs.iloc[b * args.per_type:(b + 1) * args.per_type] for b in range(args.ring_size)]
            for k in range(args.ring_size):
                slot_id = f"P{(ring - 1) * args.ring_size + k + 1:03d}"
                h_texts = [(p, "h") for _, p in sets[k].iterrows()]
                a_texts = [(p, "a") for _, p in sets[(k + 1) % args.ring_size].iterrows()]
                h_order, a_order = rng.permutation(len(h_texts)), rng.permutation(len(a_texts))
                # People may stop after the first `required` items, so those must be type-balanced:
                # the first `required` items hold required/2 human + required/2 AI texts, shuffled,
                # and the optional rest hold the remaining texts, shuffled.
                first = [h_texts[j] for j in h_order[:k_req]] + [a_texts[j] for j in a_order[:k_req]]
                rest = [h_texts[j] for j in h_order[k_req:]] + [a_texts[j] for j in a_order[k_req:]]
                texts = ([first[j] for j in rng.permutation(len(first))]
                         + [rest[j] for j in rng.permutation(len(rest))])
                for item, (p, half) in enumerate(texts, 1):
                    raw = str(p[f"text_{half}"])
                    shown = strip_markdown(raw)
                    rows.append({"slot_id": slot_id, "block": block, "ring": ring, "position": "ABCDEFGH"[k],
                                 "item": item, "text_id": p[f"text_id_{half}"], "pair_id": p["source_id"],
                                 "text_type": p[f"text_type_{half}"], "source": p[f"source_{half}"],
                                 "pair_model": p["model_a"], "had_markdown": has_markdown(raw),
                                 "words": len(shown.split()), "_text": shown})
    return pd.DataFrame(rows)


def check_plan(args, plan):
    per_slot = plan.groupby("slot_id")["text_type"].value_counts().unstack(fill_value=0)
    assert (per_slot["human_written"] == args.per_type).all() and (per_slot["ai_generated"] == args.per_type).all()
    assert plan.groupby(["slot_id", "pair_id"]).size().max() == 1, "a slot got both halves of a pair"
    assert (plan.groupby("pair_id")["slot_id"].nunique() == 2).all(), "a pair is not split across two slots"
    assert plan.groupby("pair_id")["ring"].nunique().max() == 1, "a pair spans two rings"
    assert plan["text_id"].is_unique, "a text appears twice"
    first = plan[plan["item"] <= args.required].groupby("slot_id")["text_type"].value_counts()
    assert (first == args.required // 2).all() and len(first) == 2 * plan["slot_id"].nunique(), \
        "first required items are not type-balanced"


def write_sheet(path, items):
    """One sheet: A1 'original texts' with the texts below in order, B1 'paraphrases' to fill in."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Texts"
    ws["A1"], ws["B1"] = "original texts", "paraphrases"
    ws["A1"].font = ws["B1"].font = Font(bold=True)
    for i, text in enumerate(items, 2):
        ws.cell(row=i, column=1, value=text)
        ws.row_dimensions[i].height = min(409, 15 * (len(text) // 80 + 2))  # 409 = Excel max
    for col in "AB":
        ws.column_dimensions[col].width = 80
        for c in ws[col][1:len(items) + 1]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(path)


def write_texts(out_dir, plan, source):
    """Every planned text as participants see it (markdown stripped), in test.csv's format.

    text = stripped text, raw_text = original. Detector scores are dropped because they belong
    to the raw text; rescore with inference.py. Also the --input for paraphrase.py's AI baseline.
    """
    from datasets import Dataset, disable_progress_bars

    disable_progress_bars()
    shown = plan.set_index("text_id")
    out = source.set_index("text_id").loc[shown.index].reset_index()
    out["raw_text"] = out["text"]
    out["text"] = shown["_text"].values
    for c in ["had_markdown", "pair_id", "slot_id", "ring", "block"]:
        out[c] = shown[c].values
    out = out.drop(columns=[c for c in out.columns if c.endswith("_score") and c not in LABEL_SCORE_COLS])
    out.to_csv(os.path.join(out_dir, "all_texts.csv"), index=False)
    Dataset.from_pandas(out, preserve_index=False).save_to_disk(os.path.join(out_dir, "all_texts_arrow"))
    with open(os.path.join(out_dir, "text_ids.txt"), "w") as f:
        f.write("\n".join(plan["text_id"].astype(str)) + "\n")


def run_plan(args):
    plan_path = os.path.join(args.out_dir, "assignments.csv")
    source = load_source(args.input, args.exclude_sources)
    if args.rewrite_sheets:
        if not os.path.exists(plan_path):
            raise SystemExit(f"No plan at {plan_path}; run plan without --rewrite_sheets first.")
        plan = pd.read_csv(plan_path)
        raw_by_id = source.set_index("text_id")["text"]
        plan["_text"] = plan["text_id"].map(lambda t: strip_markdown(raw_by_id[t]))
        print(f"Rebuilding sheets for the existing plan ({plan['slot_id'].nunique()} slots); nothing redrawn.")
    else:
        if os.path.exists(plan_path):
            raise SystemExit(f"A plan already exists at {plan_path} and sheets may be out. Use "
                             "--rewrite_sheets to rebuild sheets, or move the folder to start over.")
        plan = build_plan(args, source)
    check_plan(args, plan)

    os.makedirs(os.path.join(args.out_dir, "sheets"), exist_ok=True)
    for slot_id, g in plan.groupby("slot_id"):
        write_sheet(os.path.join(args.out_dir, "sheets", f"{slot_id}.xlsx"), g.sort_values("item")["_text"].tolist())
    plan[PLAN_COLS].to_csv(plan_path, index=False)
    write_texts(args.out_dir, plan, source)

    pairs = plan.drop_duplicates("pair_id")
    words = plan.groupby("slot_id")["words"].sum()
    print(f"{plan['slot_id'].nunique()} slots in {plan['ring'].nunique()} rings "
          f"({plan['block'].nunique()} blocks), {len(pairs)} pairs, {len(plan)} texts.")
    print("Pairs per source x generator in each block:")
    print(pd.crosstab([pairs["block"]], [pairs["source"]]).to_string())
    print(pd.crosstab([pairs["block"]], [pairs["pair_model"]]).to_string())
    print(f"Words per slot: median {words.median():.0f}, range {words.min()}-{words.max()}. "
          f"Markdown stripped from {plan['had_markdown'].sum()} texts "
          f"({plan.groupby('text_type')['had_markdown'].sum().to_dict()}).")
    print(f"Wrote {plan_path}, sheets/, all_texts.csv/_arrow, text_ids.txt in {args.out_dir}/")


# ---------------------------------------------------------------- enroll

def find_col(df, word):
    cols = [c for c in df.columns if word in c.lower()]
    return cols[0] if cols else None


def run_enroll(args):
    plan_path = os.path.join(args.out_dir, "assignments.csv")
    roster_path = os.path.join(args.out_dir, "roster.csv")
    if not os.path.exists(plan_path):
        raise SystemExit(f"No plan at {plan_path}; run the plan command first.")
    plan = pd.read_csv(plan_path)
    ring_of = plan.drop_duplicates("slot_id").set_index("slot_id")["ring"].to_dict()
    slots = sorted(ring_of)

    form = pd.read_csv(args.signups)
    email_col = find_col(form, "email")
    if email_col is None:
        raise SystemExit(f"No email column found in {args.signups}; columns are {list(form.columns)}")
    name_col = find_col(form, "name")

    roster = pd.read_csv(roster_path) if os.path.exists(roster_path) else pd.DataFrame(columns=ROSTER_COLS)
    known = set(roster["email"])
    free = [s for s in slots if s not in set(roster["slot_id"])]
    new_rows, no_slot = [], []
    for _, r in form.iterrows():  # form exports are in submission order
        email = str(r[email_col]).strip().lower()
        if not email or email == "nan" or email in known:
            continue
        known.add(email)
        if not free:
            no_slot.append(email)
            continue
        name = str(r[name_col]).strip() if name_col else ""
        new_rows.append({"slot_id": free.pop(0), "name": name, "email": email, "filled_by": args.filled_by})

    roster = pd.DataFrame(roster.to_dict("records") + new_rows, columns=ROSTER_COLS)
    roster.to_csv(roster_path, index=False)
    for row in new_rows:
        print(f"  send sheets/{row['slot_id']}.xlsx -> {row['email']}")
    print(f"Enrolled {len(new_rows)} new ({args.filled_by}). {len(roster)} of {len(slots)} slots filled, "
          f"{len(free)} free.")
    if no_slot:
        print(f"No free slots left for {len(no_slot)} sign-ups: {', '.join(no_slot)}")
    if free:
        # A started ring with empty slots leaves pairs whose other half nobody paraphrases.
        started = {ring_of[s] for s in roster["slot_id"]}
        gaps = [s for s in free if ring_of[s] in started]
        if gaps:
            print(f"Empty slots in started rings (fill these first, e.g. with friends): {', '.join(gaps)}")


# ---------------------------------------------------------------- export_pool

def run_export_pool(args):
    """Both halves of every pair in the pool, markdown stripped, in test.csv's format.

    For the AI paraphraser (inverse-model training data). Texts assigned to human participants
    are flagged (assigned_to_humans) and come first, so an interrupted paraphrase run has done
    them; when training, exclude every pair whose pair_id is assigned, or the test originals leak.
    """
    from datasets import Dataset, disable_progress_bars

    disable_progress_bars()
    source = load_source(args.input, args.exclude_sources)
    pairs = load_pairs(source)
    halves = [pairs[[c for c in pairs.columns if c.endswith(suf)] + ["source_id"]]
              .rename(columns=lambda c: c[:-2] if c.endswith(suf) else c) for suf in ("_h", "_a")]
    pool = pd.concat(halves, ignore_index=True)
    pool["pair_id"] = pool["source_id"]
    pool["raw_text"] = pool["text"]
    pool["text"] = pool["raw_text"].map(strip_markdown)
    pool["had_markdown"] = pool["raw_text"].map(has_markdown)
    pool = pool.drop(columns=[c for c in pool.columns if c.endswith("_score") and c not in LABEL_SCORE_COLS])

    plan_path = os.path.join(args.out_dir, "assignments.csv")
    assigned = set(pd.read_csv(plan_path)["text_id"]) if os.path.exists(plan_path) else set()
    if not assigned:
        print(f"No plan at {plan_path}; assigned_to_humans will be False everywhere.")
    pool["assigned_to_humans"] = pool["text_id"].isin(assigned)
    pool = pool.sort_values(["assigned_to_humans", "pair_id", "text_type"],
                            ascending=[False, True, False]).reset_index(drop=True)
    assert pool["text_id"].is_unique

    os.makedirs(args.out_dir, exist_ok=True)
    pool.to_csv(os.path.join(args.out_dir, "pool_texts.csv"), index=False)
    Dataset.from_pandas(pool, preserve_index=False).save_to_disk(os.path.join(args.out_dir, "pool_texts_arrow"))
    with open(os.path.join(args.out_dir, "pool_text_ids.txt"), "w") as f:
        f.write("\n".join(pool["text_id"].astype(str)) + "\n")
    print(f"{len(pool)} texts from {pool['pair_id'].nunique()} pairs "
          f"({pool['assigned_to_humans'].sum()} assigned to humans, listed first). "
          f"Markdown stripped from {pool['had_markdown'].sum()}. "
          f"Wrote pool_texts.csv/_arrow and pool_text_ids.txt in {args.out_dir}/")


def main():
    args = parse_args()
    {"plan": run_plan, "enroll": run_enroll, "export_pool": run_export_pool}[args.command](args)


if __name__ == "__main__":
    main()
