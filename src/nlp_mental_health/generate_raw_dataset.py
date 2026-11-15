# -*- coding: utf-8 -*-
"""
generate_raw_dataset.py
=======================
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead

Generates a representative synthetic mental-health text dataset into
data/raw/mental_health_corpus.csv with columns:
    statement  : the raw user-written text
    status     : one of Anxiety | Depression | Suicidal | Normal |
                 Stress | Bipolar | Personality disorder

The class distribution mimics the real Kaggle
"Sentiment Analysis for Mental Health" dataset proportions.
Random seed = 3 for full reproducibility.
"""

import pathlib
import random
import pandas as pd
import numpy as np

RANDOM_SEED = 3
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_PATH = PROJECT_ROOT / "data" / "raw" / "mental_health_corpus.csv"

# ---------------------------------------------------------------------------
# Template pools per class
# ---------------------------------------------------------------------------

TEMPLATES: dict[str, list[str]] = {
    "Anxiety": [
        "I can't stop worrying about everything that might go wrong today.",
        "My heart races and I feel like something terrible is about to happen.",
        "I haven't been able to sleep because my mind just won't quiet down.",
        "Every little thing feels like it could spiral into a disaster.",
        "I feel constant dread even when nothing is actually wrong.",
        "I keep checking and rechecking things because I'm so afraid of making a mistake.",
        "Social situations make me feel like everyone is judging me harshly.",
        "I panic in crowds and have to leave immediately.",
        "I can't go to the grocery store without feeling like I am going to have a panic attack.",
        "My hands shake and my breathing gets short whenever I have to speak in public.",
        "I always expect the worst possible outcome no matter what I do.",
        "I am constantly on edge and I don't know why.",
        "Even small decisions feel overwhelming and paralyzing to me.",
        "I avoid phone calls because the anxiety is too much to handle.",
        "I wake up at 3am convinced something is very wrong even if everything is fine.",
        "I cannot relax even when I try breathing exercises.",
        "My stomach is in knots all the time from worry.",
        "I feel like I need to escape but there is nowhere to go.",
        "The anticipation of bad events feels worse than if they actually happened.",
        "I replay conversations in my head for hours worrying I said the wrong thing.",
        "Being around people drains me completely because of the constant anxiety.",
        "I have been skipping work because leaving the house feels impossible.",
        "I can't eat properly because anxiety kills my appetite every single day.",
        "I am terrified of losing control in public and embarrassing myself.",
        "Even good news doesn't relax me because I'm waiting for the catch.",
    ],
    "Depression": [
        "I haven't felt joy or pleasure in anything for months now.",
        "Getting out of bed feels like an impossible task every single morning.",
        "I feel completely empty inside like there is nothing left of me.",
        "Nothing excites me anymore, not even things I used to love.",
        "I sleep too much but still feel exhausted every single day.",
        "I have been crying for no apparent reason at all.",
        "I feel worthless and like a burden to everyone around me.",
        "My appetite is completely gone and food has no taste anymore.",
        "I can't concentrate on even the simplest tasks at work.",
        "I feel utterly hopeless about the future and what lies ahead.",
        "I have been isolating myself from friends and family for weeks.",
        "Everything feels grey and dull no matter what I try to do.",
        "I can't remember the last time I truly laughed or smiled genuinely.",
        "The smallest chores feel like climbing a mountain to me.",
        "I feel like a failure at everything I attempt.",
        "I have no energy to do anything other than lie in bed.",
        "I keep thinking that everyone would be better off without me.",
        "I feel disconnected from my own body like I'm watching myself from outside.",
        "I don't see a point in trying anymore because nothing ever gets better.",
        "Life feels like a heavy weight pressing down on my chest constantly.",
        "I cancel plans constantly because I can't muster the will to go out.",
        "I feel invisible and unimportant no matter how much I try.",
        "My self-esteem is at an all-time low and I don't know how to fix it.",
        "I feel chronically lonely even when I'm surrounded by people.",
        "I haven't showered or taken care of myself in days because I just don't care.",
    ],
    "Suicidal": [
        "I keep thinking about ending my pain permanently.",
        "I have been researching ways to end my life and it feels like a relief.",
        "I don't see any reason to continue living in this much pain.",
        "I have been saying goodbye to people without them knowing why.",
        "I wrote a letter to my family explaining why I can't go on.",
        "The only thought that brings me comfort is the idea that it could all stop.",
        "I feel like death would be an escape from this unbearable suffering.",
        "I am tired of fighting to stay alive every single day.",
        "Nobody would miss me if I were gone, I truly believe that.",
        "I have made a plan and I know exactly when and how I will do it.",
        "Every day I wake up and feel disappointed that I am still here.",
        "I look at sharp objects and think how easy it would be to stop the pain.",
        "I told no one but I have been collecting pills just in case.",
        "I feel completely trapped and death seems like the only exit.",
        "I am not afraid of dying, I am afraid of living like this forever.",
        "I gave away my most valued possessions because I will not need them.",
        "The thought of suicide gives me more peace than anything else right now.",
        "I am exhausted from pretending to be okay when I want to die.",
        "My family keeps telling me things will improve but they will not.",
        "I am done with everything and I have made my decision.",
    ],
    "Normal": [
        "I had a great day today and I'm feeling really grateful for it.",
        "I went for a walk and enjoyed the fresh air and sunshine.",
        "I cooked a new recipe for dinner and it turned out delicious.",
        "My friends came over last night and we laughed all evening.",
        "I finished reading a book I've been working through for a while.",
        "Work was productive today and I feel accomplished.",
        "I took a nap this afternoon and woke up feeling refreshed.",
        "I signed up for a yoga class and I'm excited to start.",
        "I called my mom and we had a lovely conversation for an hour.",
        "I feel pretty good today, nothing special happened but I'm content.",
        "I watched a movie with my partner and it was a really nice evening.",
        "I managed to exercise this morning before work for the first time.",
        "I organized my desk and now I feel so much more productive.",
        "I volunteered at a local shelter and it felt meaningful.",
        "The weather is beautiful today and I'm going to enjoy it.",
        "I've been sleeping really well lately and my energy is high.",
        "I had a breakthrough at work today and my manager complimented me.",
        "I've been journaling lately and it really helps me process my thoughts.",
        "I feel balanced and calm today which is a nice change.",
        "I am looking forward to the weekend trip I have planned with my family.",
        "I adopted a puppy last week and he brings me so much joy every day.",
        "I feel confident and prepared for the presentation I have tomorrow.",
        "I ate healthy today and went for a 30-minute jog in the park.",
        "I am grateful for the small things in life like a warm cup of coffee.",
        "I spent the morning painting and it was incredibly relaxing.",
    ],
    "Stress": [
        "I have so many deadlines at work and I don't know how I'll meet them.",
        "I am completely overwhelmed by everything on my plate right now.",
        "I keep forgetting things because there is just too much going on.",
        "My boss keeps adding more tasks without asking if I have capacity.",
        "I haven't had a day off in three weeks and I am running on empty.",
        "Financial pressure is crushing me and I don't see a way out.",
        "I am juggling too many responsibilities and dropping balls everywhere.",
        "I can't switch off from work mode even when I am at home.",
        "I snap at my family because I'm so stressed and that makes me feel guilty.",
        "Every email I get is another demand on my already stretched time.",
        "I feel like I'm constantly putting out fires rather than making progress.",
        "I haven't had time to eat properly or exercise in weeks.",
        "The stress is causing headaches and tension in my shoulders.",
        "I lie awake at night making mental lists of everything I need to do.",
        "I am afraid of failing at this project because so much is riding on it.",
        "I feel like I am always behind no matter how hard I work.",
        "Taking care of my sick parent while working full time is breaking me.",
        "I am so stressed about my exams that I can barely study.",
        "My relationship is suffering because I bring my work stress home.",
        "I haven't laughed in weeks because everything feels so serious and heavy.",
        "I am running on caffeine and adrenaline and I know it is not sustainable.",
        "The constant noise and demands around me are driving me crazy.",
        "I feel productive pressure but also like I'm about to snap.",
        "I don't have time to think, let alone relax or breathe.",
        "The uncertainty about my job security is making everything harder.",
    ],
    "Bipolar": [
        "Last week I felt on top of the world but now I can barely get out of bed.",
        "I spent three thousand dollars on things I don't need during a high phase.",
        "My mood swings are so intense that I don't recognize myself sometimes.",
        "I haven't slept in four days but I feel like I have limitless energy.",
        "I make impulsive decisions during my high periods that I regret deeply.",
        "One moment I'm euphoric and the next I'm in absolute despair.",
        "My episodes are getting longer and harder to manage on my own.",
        "I talk so fast during my highs that people can't keep up with me.",
        "I started five new projects during my manic phase and finished none.",
        "During my low phases I genuinely forget what it felt like to be happy.",
        "I feel like two completely different people living in one body.",
        "When I'm manic I feel invincible but when I crash it's devastating.",
        "I have been hospitalized twice because my mania got out of control.",
        "My relationships have suffered tremendously because of my mood instability.",
        "I know rationally that the high won't last but it feels so good to be there.",
        "I can't hold down a job because my episodes are unpredictable.",
        "During mania I don't need sleep but during depression I sleep all day.",
        "My family walks on eggshells not knowing which version of me they'll get.",
        "I feel grandiose and special during highs and worthless during lows.",
        "My medication helps but I miss the euphoria of my manic episodes.",
        "The cycling between extremes is exhausting for me and everyone around me.",
        "I make promises during my high periods that I simply cannot keep.",
        "People misunderstand me and think I'm just being dramatic about my moods.",
        "I often don't realize I'm in a manic episode until it's too late.",
        "The depression after a manic episode is always darker and deeper.",
    ],
    "Personality disorder": [
        "I am terrified of being abandoned and I will do anything to prevent it.",
        "My sense of self changes so completely depending on who I am with.",
        "I go from idolizing someone to hating them completely in a single day.",
        "I engage in self-harm when my emotions become too overwhelming.",
        "I feel chronically empty inside like there is a void that nothing fills.",
        "My rage is so intense and comes out of nowhere and I feel ashamed.",
        "I have an unstable self-image and I don't know who I truly am.",
        "My impulsive behaviors cause harm to myself and my relationships.",
        "I dissociate and feel like I am not real or that the world is not real.",
        "I have paranoid thoughts about people's intentions even those I love.",
        "I struggle greatly with trust and always expect to be hurt.",
        "My relationships are intense, unstable, and always end in pain.",
        "I cannot tolerate being alone even for a short period of time.",
        "I interpret ambiguous situations as rejections even when they are not.",
        "My emotional pain is so acute that physical pain feels like a relief.",
        "I mirror other people's personalities because I don't know my own.",
        "I often regret things I say during emotional dysregulation episodes.",
        "I feel profoundly misunderstood by everyone including my therapist.",
        "My behaviors push people away even though I desperately need connection.",
        "I have an overwhelming fear that people will leave me if they know the real me.",
        "I feel emotions far more intensely than other people seem to.",
        "I have made several attempts to harm myself during moments of despair.",
        "I struggle to maintain stable employment due to interpersonal conflicts.",
        "I often see things as either completely good or completely bad, never in between.",
        "I feel like a burden to my loved ones and that they'd be better without me.",
    ],
}

# ---------------------------------------------------------------------------
# Class sizes — approximate real distribution
# ---------------------------------------------------------------------------
CLASS_SIZES: dict[str, int] = {
    "Anxiety":              2500,
    "Depression":           2900,
    "Suicidal":              900,   # will be merged → Depression in Task 1
    "Normal":               2200,
    "Stress":               1800,
    "Bipolar":              1300,
    "Personality disorder": 1200,
}

# ---------------------------------------------------------------------------
# Paraphrase augmentation helpers
# ---------------------------------------------------------------------------

FILLER_OPENERS = [
    "Honestly, ", "To be truthful, ", "I have to say that ", "Sometimes I feel like ",
    "More often than not, ", "It's hard to explain but ", "I've noticed that ",
    "These days ", "Lately ", "Every day ",
]

FILLER_CLOSERS = [
    " I am not sure what to do.", " It's been really hard.", " I just needed to say this.",
    " I don't know how much longer I can cope.", " I wish things were different.",
    " I am trying my best.", " I feel so alone with this.", " It is what it is.",
]


def _augment(base: str, rng: random.Random) -> str:
    """Lightly rephrase a template to increase corpus variety."""
    result = base
    if rng.random() < 0.3:
        result = rng.choice(FILLER_OPENERS) + result[0].lower() + result[1:]
    if rng.random() < 0.3:
        result = result.rstrip(".") + rng.choice(FILLER_CLOSERS)
    # Occasionally introduce minor casing artefacts (realistic user text)
    if rng.random() < 0.1:
        result = result.upper()
    return result


def build_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []

    for status, n_target in CLASS_SIZES.items():
        templates = TEMPLATES[status]
        generated = 0
        while generated < n_target:
            tmpl = rng.choice(templates)
            statement = _augment(tmpl, rng)
            # Sprinkle nulls / duplicates that Task 1 must clean (≈1 %)
            if rng.random() < 0.005:
                statement = ""       # will become NaN after replace
            rows.append({"statement": statement, "status": status})
            generated += 1
            # Inject exact duplicate ~0.5 %
            if rng.random() < 0.005 and generated < n_target:
                rows.append({"statement": statement, "status": status})
                generated += 1

    df = pd.DataFrame(rows)
    # Replace empty strings with NaN so Task 1's dropna() catches them
    df["statement"] = df["statement"].replace("", pd.NA)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    print("[generate_raw_dataset] Building synthetic mental-health corpus …")
    df = build_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"[generate_raw_dataset] Saved {len(df):,} rows → {OUT_PATH}")
    print(f"  Class distribution:\n{df['status'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
