"""Hand-written seed words for the SemAxis valence / arousal axes.

These are the ONLY definition of valence and arousal in the encoder pipeline:
fastText + SemAxis turn them into word scores, the top-5% sentences become
pseudo-labels, and the encoder learns from those. Nothing here is a learned
or downloaded resource; every word was chosen by hand.

Selection rules (see docs/experiments/2026-11-28_jd_encoder-from-scratch.md):
  1. Frequent in OUR corpus (document frequency >= ~300 per language), so the
     fastText vector is well estimated.
  2. Unambiguous in parliamentary speech: no ritual politeness ("honourable",
     "thank", "grateful", "gentleman", "cher collègue"), no procedural words
     with an affective homonym ("order", "division", "motion", "right",
     "chair"), no party/topic labels.
  3. Axis orthogonality: each valence pole mixes high- and low-arousal words
     (outrage AND sadness on the negative side, joy AND serenity on the
     positive side); each arousal pole mixes positive and negative words.
     Otherwise SemAxis V and A collapse onto one "negativity" direction.
  4. Quantity over curation: induction quality grows a lot with the number of
     seeds (Hellrich et al. 2018: r 0.18-0.33 with 19 seeds vs 0.55 with ~1000),
     Rheault et al. 2016 used 100 lemmas per pole on Hansard. We use ~30-40 per
     pole and language and measure stability by seed resampling.
  5. Inflected forms are listed explicitly (no lemmatiser is allowed to be
     pretrained); FR/IT are translations of the EN concepts, kept only when
     the translation is itself frequent and unambiguous.

Low arousal is the hard pole: calm/serene words are rare in parliament, while
the bland, procedural register (tabled, annexe, paragraph, scheduled) is
frequent and genuinely low-arousal. We use both, but no single procedural
word that is also a topic marker.
"""

SEEDS = {
    "en": {
        "valence_pos": [
            # high-arousal positive
            "delighted", "celebrate", "wonderful", "fantastic", "excellent", "proud",
            "proudly", "success", "successful", "achievement", "inspiring", "admiration",
            "brilliant", "outstanding", "remarkable", "congratulate",
            # low-arousal positive
            "pleased", "happy", "glad", "hopeful", "peaceful", "generous", "kindness",
            "love", "beloved", "friendship", "comfort", "reassured", "welcome",
            "fortunate", "prosperity", "thrive", "benefit", "improvement", "progress",
        ],
        "valence_neg": [
            # high-arousal negative
            "outrageous", "disgraceful", "scandal", "shameful", "shame", "appalling",
            "violence", "dangerous", "hatred", "cruel", "abuse", "fraud", "lies",
            # low-arousal negative
            "sadly", "tragic", "tragedy", "suffering", "grief", "misery", "poverty",
            "disappointed", "disappointing", "unfortunately", "failure", "failed",
            "worse", "worst", "loss", "harm", "damage", "neglect", "injustice", "unfair",
            "inadequate", "regrettable", "decline", "weak",
        ],
        "arousal_high": [
            # negative
            "outrage", "outrageous", "anger", "angry", "scandal", "crisis", "emergency",
            "urgent", "urgently", "alarming", "chaos", "attack", "violence", "threat",
            "dangerous", "shocking", "terrible", "storm",
            # positive / neutral
            "delighted", "excited", "thrilled", "celebrate", "passion", "passionate",
            "victory", "amazing", "dramatic", "dramatically", "rapidly", "immediately",
            "exciting", "vibrant", "energetic", "boost", "rush", "eager",
        ],
        "arousal_low": [
            # calm register
            "calm", "quiet", "quietly", "peaceful", "patient", "patience", "steady",
            "gradually", "routine", "modest", "ordinary", "normal", "simple",
            "comfortable", "rest", "stable",
            # bland / administrative register
            "tabled", "paragraph", "annually", "scheduled", "timetable", "outlined",
            "described", "noted", "technical", "consistent",
            # low-energy negative
            "tired", "boring", "slow", "slowly", "wait", "waiting", "alone", "empty",
            "absent", "absence",
        ],
    },
    "fr": {
        "valence_pos": [
            "heureux", "heureuse", "heureusement", "satisfait", "satisfaction", "félicite",
            "salue", "bravo", "excellent", "excellente", "formidable", "remarquable",
            "exceptionnel", "fiers", "fierté", "succès", "réussite", "réussi", "progrès",
            "avancée", "amélioration", "bénéfique", "positif", "positive", "espoir",
            "bienveillance", "hommage", "dévouement", "courage", "plaisir", "bonheur",
            "enthousiasme", "généreux", "magnifique", "joie",
        ],
        "valence_neg": [
            "scandaleux", "scandale", "honteux", "honte", "inadmissible", "inacceptable",
            "insupportable", "violence", "violences", "menace", "dangereux", "haine",
            "mépris", "mensonge",
            "malheureusement", "hélas", "tragique", "drame", "souffrance", "misère",
            "pauvreté", "précarité", "déception", "échec", "pire", "catastrophe",
            "catastrophique", "injustice", "injuste", "détresse", "inquiétude",
            "inquiétant", "peur", "grave", "désastre",
        ],
        "arousal_high": [
            "colère", "indignation", "scandale", "scandaleux", "crise", "urgence",
            "urgent", "alarmant", "chaos", "attaque", "violence", "menace", "dangereux",
            "choquant", "terrible", "brutal", "brutalement", "choc",
            "enthousiasme", "passion", "victoire", "bravo", "incroyable",
            "extraordinaire", "énorme", "dramatique", "immédiatement", "rapidement",
            "peur", "panique", "explosion",
        ],
        "arousal_low": [
            "calme", "calmement", "sereinement", "sérénité", "tranquillité", "patience",
            "progressivement", "habituel", "modeste", "ordinaire", "normal", "normale",
            "normalement", "simple", "repos", "stable", "stabilité", "régulièrement",
            "annexe", "annuellement", "calendrier", "rédactionnel", "précisé",
            "mentionné", "technique", "cohérence",
            "fatigue", "lenteur", "lentement", "attendre", "attente", "vide", "absent",
            "absence",
        ],
    },
    "it": {
        "valence_pos": [
            "felice", "felici", "lieto", "soddisfatto", "soddisfazione", "congratulazioni",
            "complimenti", "bravo", "ottimo", "eccellente", "straordinario", "notevole",
            "eccezionale", "orgogliosi", "orgoglio", "successo", "successi",
            "progresso", "miglioramento", "positivo", "positiva", "speranza",
            "affetto", "omaggio", "dedizione", "coraggio", "gioia", "piacere", "bello",
            "bella", "entusiasmo", "generoso", "amicizia", "benvenuto", "conforto",
        ],
        "valence_neg": [
            "scandaloso", "scandalo", "vergognoso", "vergogna", "inaccettabile",
            "inammissibile", "intollerabile", "violenza", "violenze", "minaccia",
            "pericoloso", "odio", "disprezzo", "bugie",
            "purtroppo", "tragico", "tragedia", "dramma", "sofferenza", "povertà",
            "delusione", "fallimento", "peggio", "peggiore", "disastro", "catastrofe",
            "ingiustizia", "ingiusto", "disperazione", "preoccupazione", "preoccupante",
            "paura", "grave", "lutto", "perdita",
        ],
        "arousal_high": [
            "rabbia", "indignazione", "scandalo", "scandaloso", "crisi", "emergenza",
            "urgente", "allarmante", "allarme", "caos", "attacco", "violenza", "minaccia",
            "pericoloso", "terribile", "brutale", "drammatico", "vergogna",
            "entusiasmo", "passione", "vittoria", "bravo", "incredibile",
            "straordinario", "enorme", "immediatamente", "rapidamente", "paura",
            "panico", "esplosione",
        ],
        "arousal_low": [
            "calma", "calmo", "serenità", "sereno", "serenamente", "tranquillo",
            "tranquillità", "pazienza", "gradualmente", "graduale", "modesto",
            "ordinario", "normale", "normalmente", "semplice", "riposo", "stabile",
            "regolarmente",
            "allegato", "annualmente", "calendario", "precisato", "tecnico",
            "coordinamento",
            "stanco", "stanchezza", "lentezza", "lentamente", "attendere", "attesa",
            "vuoto", "assente", "assenza",
        ],
    },
}

# Kept OUT of the seeds on purpose, because they are the independent signals
# used to validate the lexical axes (never train and evaluate on the same signal):
#   - intensifiers ("absolutely", "extremely", "absolument", "assolutamente")
#   - punctuation (!, ?), anaphora, imperatives, stage directions (applause...)
# Also excluded: ritual politeness ("thank", "grateful", "ringrazio",
# "honourable"), "fight/lutte/lotta" (mostly "fight against X"), "confidence /
# confiance / fiducia" (confidence votes), "solidarité/solidarietà" (funds),
# "alinéa"/"comma" (too frequent, would dominate pseudo-labels), "only"
# readings ("seul", "solo"), discourse markers ("simplement", "semplicemente").

# Neutral control words: must score near 0 on both axes (behavioural test, not training).
NEUTRAL_CHECK = {
    "en": ["table", "tuesday", "page", "number", "section", "committee", "county", "kilometre"],
    "fr": ["mardi", "page", "nombre", "article", "commission", "département", "kilomètre"],
    "it": ["martedì", "pagina", "numero", "articolo", "commissione", "provincia", "chilometro"],
}


def seeds(lang: str, axis: str):
    """Return (positive_pole, negative_pole) word lists for axis in {'valence', 'arousal'}."""
    s = SEEDS[lang]
    if axis == "valence":
        return s["valence_pos"], s["valence_neg"]
    if axis == "arousal":
        return s["arousal_high"], s["arousal_low"]
    raise ValueError(axis)
