"""Step 6 (GPU optional): validate WITHOUT ground truth, encoder vs the fastText/SemAxis baseline.

Rule: never evaluate with the signal used for training. Seeds (+ optional structural cues) built the
labels, so we evaluate on what never entered them:
  1. held-out signals on TEST sentences: audience reactions (applause -> V+, protests -> A+, V-).
     Exclamation marks are only independent when step 1 ran with --struct-weight 0 (flag --punct-independent).
  2. behavioural tests: negation lowers V, intensifier raises A, swapping only the subject moves nothing.
  3. known groups: tributes, terror attacks, new-year wishes, censure / no-confidence motions.
  4. Russell circumplex on NON-seed emotion words (quadrant accuracy) + V-A correlation.
  5. zero-shot EN -> FR/IT (when --tag was trained with --train-langs en): agreement with FR/IT signals.

Usage: python scripts/enc_06_validate.py --tag main [--zero-shot-tag en_only] [--punct-independent]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encoder.common import LANGS, OUT  # noqa: E402
from encoder.seeds import SEEDS  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402

_spec = importlib.util.spec_from_file_location("enc01", ROOT / "scripts" / "enc_01_lexical.py")
enc01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(enc01)

# ---------------------------------------------------------------- hand-written test material

NEGATION_PAIRS = {
    "en": [("This is a good decision.", "This is not a good decision."),
           ("We are happy with this agreement.", "We are not happy with this agreement."),
           ("The reform has been a success.", "The reform has never been a success."),
           ("I support this excellent proposal.", "I do not support this excellent proposal."),
           ("The results are encouraging.", "The results are not encouraging at all.")],
    "fr": [("C'est une bonne décision.", "Ce n'est pas une bonne décision."),
           ("Nous sommes satisfaits de cet accord.", "Nous ne sommes pas satisfaits de cet accord."),
           ("Cette réforme est un succès.", "Cette réforme n'a jamais été un succès."),
           ("Je soutiens cette excellente proposition.", "Je ne soutiens pas cette excellente proposition."),
           ("Les résultats sont encourageants.", "Les résultats ne sont pas du tout encourageants.")],
    "it": [("È una buona decisione.", "Non è una buona decisione."),
           ("Siamo soddisfatti di questo accordo.", "Non siamo soddisfatti di questo accordo."),
           ("Questa riforma è un successo.", "Questa riforma non è mai stata un successo."),
           ("Sostengo questa ottima proposta.", "Non sostengo questa ottima proposta."),
           ("I risultati sono incoraggianti.", "I risultati non sono affatto incoraggianti.")],
}
INTENSIFIER_PAIRS = {
    "en": [("This is a serious problem.", "This is an extremely serious problem."),
           ("The situation is difficult.", "The situation is absolutely terrible and utterly unacceptable!"),
           ("We are concerned.", "We are deeply, deeply concerned!"),
           ("The minister made a mistake.", "The minister made a truly scandalous mistake!"),
           ("It is important.", "It is absolutely vital, truly vital!")],
    "fr": [("C'est un problème sérieux.", "C'est un problème extrêmement grave."),
           ("La situation est difficile.", "La situation est absolument terrible et totalement inacceptable !"),
           ("Nous sommes préoccupés.", "Nous sommes profondément, profondément inquiets !"),
           ("Le ministre a commis une erreur.", "Le ministre a commis une erreur vraiment scandaleuse !"),
           ("C'est important.", "C'est absolument vital, vraiment vital !")],
    "it": [("È un problema serio.", "È un problema estremamente grave."),
           ("La situazione è difficile.", "La situazione è assolutamente terribile e totalmente inaccettabile!"),
           ("Siamo preoccupati.", "Siamo profondamente, profondamente preoccupati!"),
           ("Il ministro ha commesso un errore.", "Il ministro ha commesso un errore davvero scandaloso!"),
           ("È importante.", "È assolutamente vitale, davvero vitale!")],
}
SUBJECT_PAIRS = {
    "en": [("The minister has made a terrible mistake.", "The committee has made a terrible mistake."),
           ("The government welcomes this progress.", "The opposition welcomes this progress."),
           ("My colleague is right about the budget.", "The senator is right about the budget."),
           ("Farmers are suffering from this crisis.", "Teachers are suffering from this crisis.")],
    "fr": [("Le ministre a commis une terrible erreur.", "La commission a commis une terrible erreur."),
           ("Le gouvernement salue ces progrès.", "L'opposition salue ces progrès."),
           ("Mon collègue a raison sur le budget.", "Le sénateur a raison sur le budget."),
           ("Les agriculteurs souffrent de cette crise.", "Les enseignants souffrent de cette crise.")],
    "it": [("Il ministro ha commesso un errore terribile.", "La commissione ha commesso un errore terribile."),
           ("Il governo accoglie questi progressi.", "L'opposizione accoglie questi progressi."),
           ("Il mio collega ha ragione sul bilancio.", "Il senatore ha ragione sul bilancio."),
           ("Gli agricoltori soffrono per questa crisi.", "Gli insegnanti soffrono per questa crisi.")],
}
# expected signs (V, A) relative to the corpus average; 0 = no expectation
KNOWN_GROUPS = {
    "tribute": (re.compile(r"pay(?:ing)? tribute|rend(?:re|s|ons)? hommage|rendere omaggio|in memory of|"
                           r"à la mémoire de|alla memoria di", re.I), (+1, 0)),
    "terror_attack": (re.compile(r"terrorist attack|attentat|attentato|attacco terroristico", re.I), (-1, +1)),
    "new_year_wishes": (re.compile(r"happy new year|meilleurs v[œo]eux|bonne année|buon anno|auguri di buon", re.I), (+1, 0)),
    "censure_motion": (re.compile(r"motion de censure|no confidence|vote of no confidence|mozione di sfiducia", re.I), (-1, +1)),
}
# Russell quadrants: (+V,+A) excited, (-V,+A) distressed, (-V,-A) depressed, (+V,-A) relaxed. Non-seed words.
CIRCUMPLEX = {
    "en": {(1, 1): ["ecstatic", "elated", "jubilant", "exhilarated"],
           (-1, 1): ["terrified", "enraged", "furious", "panicked", "frightened"],
           (-1, -1): ["depressed", "gloomy", "lonely", "weary", "hopeless"],
           (1, -1): ["relaxed", "serene", "content", "tranquil", "relieved"]},
    "fr": {(1, 1): ["euphorique", "exalté", "enthousiasmé", "jubilation"],
           (-1, 1): ["terrifié", "furieux", "affolé", "enragé", "effrayé"],
           (-1, -1): ["déprimé", "morose", "désespéré", "abattu", "las"],
           (1, -1): ["détendu", "apaisé", "soulagé", "serein", "paisiblement"]},
    "it": {(1, 1): ["euforico", "esultante", "entusiasta", "elettrizzato"],
           (-1, 1): ["terrorizzato", "furioso", "infuriato", "spaventato", "sconvolto"],
           (-1, -1): ["depresso", "cupo", "disperato", "abbattuto", "triste"],
           (1, -1): ["rilassato", "sollevato", "contento", "pacato", "disteso"]},
}
FEEL = {"en": "I feel {}.", "fr": "Je me sens {}.", "it": "Mi sento {}."}


# ---------------------------------------------------------------- scorers

class LexicalScorer:
    def __init__(self, z_min=1.0):
        enc01._init_lex(z_min)
        self.z_min = z_min

    def __call__(self, texts, lang):
        r = enc01._score_rows(([lang] * len(texts), list(texts), self.z_min))
        return np.nan_to_num(r[:, :2])


class EncoderScorer:
    def __init__(self, tag):
        from encoder.model import load_finetuned, tokenizer
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        rnd = (OUT / "finetune" / tag / "FINAL").read_text().strip()
        self.model = load_finetuned(OUT / "finetune" / tag / rnd, self.dev)
        self.sp = tokenizer()

    def __call__(self, texts, lang):
        from encoder.model import predict
        return predict(self.model, self.sp, list(texts), dev=self.dev)


def behaviour(scorer, scale: np.ndarray) -> dict:
    m = {}
    for lang in LANGS:
        a = scorer([x for x, _ in NEGATION_PAIRS[lang]], lang); b = scorer([y for _, y in NEGATION_PAIRS[lang]], lang)
        m[f"neg_lowers_V_{lang}"] = float(np.mean(b[:, 0] < a[:, 0]))
        a = scorer([x for x, _ in INTENSIFIER_PAIRS[lang]], lang); b = scorer([y for _, y in INTENSIFIER_PAIRS[lang]], lang)
        m[f"intens_raises_A_{lang}"] = float(np.mean(b[:, 1] > a[:, 1]))
        a = scorer([x for x, _ in SUBJECT_PAIRS[lang]], lang); b = scorer([y for _, y in SUBJECT_PAIRS[lang]], lang)
        m[f"subject_shift_sd_{lang}"] = float(np.mean(np.abs(a - b) / scale))  # in corpus SDs; lower = better
        seeds_l = {w for v in SEEDS[lang].values() for w in v}
        hits = []
        for (sv, sa), ws in CIRCUMPLEX[lang].items():
            ws = [w for w in ws if w not in seeds_l]
            p = scorer([FEEL[lang].format(w) for w in ws], lang)
            hits += list((np.sign(p[:, 0]) == sv) & (np.sign(p[:, 1]) == sa))
        m[f"circumplex_quadrant_acc_{lang}"] = float(np.mean(hits))
    return m


def signals(s: pd.DataFrame, V: np.ndarray, A: np.ndarray, punct: bool, prefix: str) -> dict:
    m = {}
    for lang in LANGS:
        k = (s.lang == lang).values
        if k.sum() < 100:
            continue
        g = s[k]
        app, pro = (g.n_applause > 0).values, (g.n_protest > 0).values
        if app.sum() >= 20:
            m[f"{prefix}V_applause_rho_{lang}"] = float(spearmanr(V[k], app)[0])
        if pro.sum() >= 20:
            m[f"{prefix}A_protest_rho_{lang}"] = float(spearmanr(A[k], pro)[0])
            m[f"{prefix}V_protest_rho_{lang}"] = float(spearmanr(V[k], pro)[0])
        if punct:
            m[f"{prefix}A_exclam_rho_{lang}"] = float(spearmanr(A[k], (g.excl > 0).values)[0])
        m[f"{prefix}VA_corr_{lang}"] = float(np.corrcoef(V[k], A[k])[0, 1])
        for gname, (rx, (ev, ea)) in KNOWN_GROUPS.items():
            hit = g.text.str.contains(rx).values
            if hit.sum() >= 20:
                zv = (V[k][hit].mean() - V[k].mean()) / V[k].std()
                za = (A[k][hit].mean() - A[k].mean()) / A[k].std()
                m[f"{prefix}group_{gname}_zV_{lang}"] = float(zv)
                m[f"{prefix}group_{gname}_zA_{lang}"] = float(za)
                ok = [np.sign(zv) == ev] if ev else []
                ok += [np.sign(za) == ea] if ea else []
                m[f"{prefix}group_{gname}_ok_{lang}"] = float(np.mean(ok))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--zero-shot-tag", default=None, help="a tag fine-tuned with --train-langs en")
    ap.add_argument("--punct-independent", action="store_true",
                    help="step 1 ran with --struct-weight 0, so exclamation marks are a held-out signal")
    ap.add_argument("--max-sent", type=int, default=400_000)
    args = ap.parse_args()
    save_config(vars(args))

    lex_parts = enc01.parts("x_test_final", "lexical")
    sent_parts = enc01.parts("x_test_final", "sentences")
    s = pd.concat([pd.read_parquet(p) for p in sent_parts], ignore_index=True)
    lx = pd.concat([pd.read_parquet(p, columns=["V_lex", "A_lex"]) for p in lex_parts], ignore_index=True)
    s = pd.concat([s, lx], axis=1)
    s = s[s.n_words >= 5]
    s = s.sample(n=min(args.max_sent, len(s)), random_state=0).reset_index(drop=True)

    metrics = {}
    lex = LexicalScorer()
    metrics |= signals(s, s.V_lex.fillna(0).values, s.A_lex.fillna(0).values, args.punct_independent, "lex_")
    metrics |= {f"lex_{k}": v for k, v in behaviour(lex, np.array([s.V_lex.std(), s.A_lex.std()])).items()}

    for tag, pre in [(args.tag, "enc_"), (args.zero_shot_tag, "zs_")]:
        if not tag:
            continue
        sc = EncoderScorer(tag)
        p = np.zeros((len(s), 2), dtype=np.float32)
        for lang in LANGS:
            k = (s.lang == lang).values
            if k.any():
                p[k] = sc(s.text.values[k], lang)
        metrics |= signals(s, p[:, 0], p[:, 1], args.punct_independent, pre)
        metrics |= {f"{pre}{k}": v for k, v in behaviour(sc, p.std(0)).items()}
        for lang in LANGS:  # agreement with the lexical teacher (high = learned it; not a quality score)
            k = (s.lang == lang).values
            if k.sum() > 100:
                metrics[f"{pre}agree_lex_V_{lang}"] = float(spearmanr(p[k, 0], s.V_lex.fillna(0).values[k])[0])
                metrics[f"{pre}agree_lex_A_{lang}"] = float(spearmanr(p[k, 1], s.A_lex.fillna(0).values[k])[0])
        del sc
    print(json.dumps(metrics, indent=1, sort_keys=True))
    save_metrics(metrics)


if __name__ == "__main__":
    main()
