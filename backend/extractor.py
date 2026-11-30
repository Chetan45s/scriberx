"""
Clinical information extractor: consultation transcript -> structured visit note.

Runs fully offline with zero API keys. It uses curated medical lexicons,
negation detection and pattern rules tuned for doctor-patient conversations.
Every extracted item carries an `evidence` sentence so the doctor can verify
where it came from before confirming the form.

If a local Ollama server is available (no keys needed), `llm.py` can refine
the result, but this module is always the baseline and never needs network.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Lexicons  (canonical name -> list of surface forms, lower-case)
# --------------------------------------------------------------------------

SYMPTOMS: dict[str, list[str]] = {
    "Headache": ["headache", "headaches", "head ache", "head pain", "pain in my head", "head is paining", "head hurts"],
    "Dizziness": ["dizziness", "dizzy", "giddiness", "giddy", "light headed", "lightheaded", "light-headed"],
    "Vertigo": ["vertigo", "room is spinning", "room spinning", "spinning sensation", "everything spins", "spinning"],
    "Nausea": ["nausea", "nauseous", "feel like vomiting", "feel like throwing up"],
    "Vomiting": ["vomiting", "vomit", "vomited", "threw up", "throwing up"],
    "Photophobia": ["sensitivity to light", "sensitive to light", "light sensitivity", "light bothers", "bright light", "photophobia"],
    "Phonophobia": ["sensitivity to sound", "sensitive to sound", "sensitive to noise", "noise bothers", "loud sounds", "phonophobia"],
    "Visual aura": ["aura", "zigzag lines", "flashing lights", "zig zag", "zig-zag"],
    "Blurred vision": ["blurred vision", "blurry vision", "vision is blurry", "blurring of vision", "vision blurs"],
    "Double vision": ["double vision", "seeing double", "diplopia"],
    "Numbness": ["numbness", "numb"],
    "Tingling": ["tingling", "pins and needles", "burning feet", "burning sensation"],
    "Weakness": ["weakness", "weak", "loss of strength"],
    "Seizure": ["seizure", "seizures", "fits", "convulsion", "convulsions", "jerking"],
    "Loss of consciousness": ["loss of consciousness", "lost consciousness", "passed out", "fainted", "fainting", "blackout", "black out", "unconscious"],
    "Tremor": ["tremor", "tremors", "shaking hands", "hands shake", "hand shakes", "trembling"],
    "Memory loss": ["memory loss", "forgetfulness", "forgetful", "forgetting things", "memory problem", "memory issues", "poor memory"],
    "Confusion": ["confusion", "confused", "disoriented"],
    "Slurred speech": ["slurred speech", "slurring", "difficulty speaking", "trouble speaking", "speech problem"],
    "Imbalance": ["imbalance", "loss of balance", "unsteady", "unsteadiness", "difficulty walking", "trouble walking", "balance problem"],
    "Neck pain": ["neck pain", "pain in my neck", "neck stiffness", "stiff neck"],
    "Back pain": ["back pain", "lower back pain", "pain in my back", "backache"],
    "Radiating leg pain": ["pain radiating to the leg", "pain going down my leg", "shooting pain in my leg", "sciatica pain"],
    "Facial pain": ["facial pain", "face pain", "pain in my face", "electric shock like pain"],
    "Facial weakness": ["facial droop", "face drooping", "mouth deviated", "deviation of mouth", "face is drooping"],
    "Tinnitus": ["tinnitus", "ringing in my ears", "ringing in the ears", "ringing in ears", "buzzing in ears"],
    "Fatigue": ["fatigue", "tired", "tiredness", "exhausted", "lethargy", "lethargic", "low energy"],
    "Insomnia": ["insomnia", "can't sleep", "cannot sleep", "trouble sleeping", "difficulty sleeping", "not sleeping well", "poor sleep", "sleepless"],
    "Anxiety": ["anxiety", "anxious", "panic", "nervousness", "worried all the time"],
    "Low mood": ["low mood", "depressed", "feeling sad", "feeling low", "hopeless"],
    "Fever": ["fever", "feverish", "high temperature"],
    "Cough": ["cough", "coughing"],
    "Chest pain": ["chest pain", "pain in my chest", "chest tightness"],
    "Breathlessness": ["breathlessness", "shortness of breath", "short of breath", "difficulty breathing", "breathless"],
    "Palpitations": ["palpitations", "heart racing", "heart pounding", "racing heart"],
    "Abdominal pain": ["abdominal pain", "stomach pain", "stomach ache", "pain in my stomach", "pain in abdomen"],
    "Joint pain": ["joint pain", "joint pains", "knee pain", "pain in my joints"],
    "Muscle cramps": ["muscle cramps", "cramps", "cramping"],
    "Stiffness": ["stiffness", "rigidity", "stiff"],
    "Loss of appetite": ["loss of appetite", "not hungry", "no appetite", "poor appetite"],
    "Weight loss": ["weight loss", "losing weight", "lost weight"],
}

CONDITIONS: dict[str, list[str]] = {
    "Diabetes mellitus": ["diabetes", "diabetic", "sugar problem", "high sugar"],
    "Hypertension": ["hypertension", "high blood pressure", "high bp", "bp problem", "blood pressure problem", "blood pressure"],
    "Hypothyroidism": ["hypothyroidism", "thyroid problem", "thyroid issue", "low thyroid", "thyroid"],
    "Asthma": ["asthma"],
    "Epilepsy": ["epilepsy", "seizure disorder"],
    "Stroke": ["stroke", "paralysis attack"],
    "Heart disease": ["heart disease", "heart attack", "heart problem", "coronary"],
    "Kidney disease": ["kidney disease", "kidney problem", "renal"],
    "Depression": ["depression"],
    "Migraine": ["migraine", "migraines"],
    "Head injury": ["head injury", "hit my head", "fell on my head", "head trauma"],
    "High cholesterol": ["cholesterol"],
}

DIAGNOSES: dict[str, list[str]] = {
    "Migraine with aura": ["migraine with aura", "classic migraine"],
    "Migraine without aura": ["migraine without aura", "common migraine"],
    "Chronic migraine": ["chronic migraine"],
    "Migraine": ["migraine"],
    "Vestibular migraine": ["vestibular migraine"],
    "Tension-type headache": ["tension type headache", "tension-type headache", "tension headache"],
    "Cluster headache": ["cluster headache"],
    "Medication overuse headache": ["medication overuse headache", "rebound headache"],
    "Benign paroxysmal positional vertigo (BPPV)": ["bppv", "benign paroxysmal positional vertigo", "positional vertigo"],
    "Vestibular neuritis": ["vestibular neuritis", "labyrinthitis"],
    "Epilepsy": ["epilepsy", "seizure disorder"],
    "Focal seizures": ["focal seizure", "partial seizure"],
    "Generalized tonic-clonic seizures": ["generalized seizure", "tonic clonic", "tonic-clonic"],
    "Peripheral neuropathy": ["peripheral neuropathy", "neuropathy"],
    "Diabetic peripheral neuropathy": ["diabetic neuropathy", "diabetic peripheral neuropathy"],
    "Carpal tunnel syndrome": ["carpal tunnel"],
    "Parkinson's disease": ["parkinson", "parkinsons", "parkinson's"],
    "Essential tremor": ["essential tremor"],
    "Ischemic stroke": ["ischemic stroke", "ischaemic stroke", "stroke"],
    "Transient ischemic attack (TIA)": ["transient ischemic attack", "tia", "mini stroke"],
    "Bell's palsy": ["bell's palsy", "bells palsy", "facial palsy"],
    "Sciatica / Lumbar radiculopathy": ["sciatica", "lumbar radiculopathy", "slipped disc", "disc prolapse"],
    "Cervical spondylosis": ["cervical spondylosis", "cervical spondylitis"],
    "Multiple sclerosis": ["multiple sclerosis"],
    "Dementia": ["dementia", "alzheimer", "alzheimer's"],
    "Mild cognitive impairment": ["mild cognitive impairment"],
    "Trigeminal neuralgia": ["trigeminal neuralgia"],
    "Restless legs syndrome": ["restless legs", "restless leg"],
    "Vitamin B12 deficiency": ["b12 deficiency", "vitamin b12 deficiency"],
    "Insomnia disorder": ["insomnia"],
    "Generalized anxiety disorder": ["anxiety disorder", "generalized anxiety"],
    "Depressive disorder": ["depression", "depressive disorder"],
    "Hypertension": ["hypertension"],
    "Type 2 diabetes mellitus": ["type 2 diabetes", "type two diabetes"],
    "Viral fever": ["viral fever", "viral infection"],
    "Sinusitis": ["sinusitis"],
}

DRUGS: dict[str, list[str]] = {
    "Paracetamol": ["paracetamol", "acetaminophen", "crocin", "dolo", "calpol"],
    "Ibuprofen": ["ibuprofen", "brufen"],
    "Naproxen": ["naproxen", "naprosyn"],
    "Aspirin": ["aspirin", "ecosprin"],
    "Diclofenac": ["diclofenac", "voveran"],
    "Sumatriptan": ["sumatriptan", "suma triptan"],
    "Rizatriptan": ["rizatriptan", "riza triptan"],
    "Naratriptan": ["naratriptan"],
    "Propranolol": ["propranolol", "propanolol", "inderal", "ciplar"],
    "Amitriptyline": ["amitriptyline", "amitryptyline", "tryptomer"],
    "Nortriptyline": ["nortriptyline"],
    "Topiramate": ["topiramate", "topamax"],
    "Flunarizine": ["flunarizine", "sibelium"],
    "Sodium valproate": ["sodium valproate", "valproate", "valproic acid", "divalproex", "valparin"],
    "Levetiracetam": ["levetiracetam", "keppra", "levipil"],
    "Carbamazepine": ["carbamazepine", "tegretol"],
    "Oxcarbazepine": ["oxcarbazepine"],
    "Phenytoin": ["phenytoin", "eptoin", "dilantin"],
    "Lamotrigine": ["lamotrigine"],
    "Gabapentin": ["gabapentin"],
    "Pregabalin": ["pregabalin", "lyrica"],
    "Clonazepam": ["clonazepam", "clonotril"],
    "Diazepam": ["diazepam"],
    "Betahistine": ["betahistine", "vertin"],
    "Cinnarizine": ["cinnarizine", "stugeron"],
    "Prochlorperazine": ["prochlorperazine", "stemetil"],
    "Ondansetron": ["ondansetron", "emeset"],
    "Domperidone": ["domperidone", "domstal"],
    "Metoclopramide": ["metoclopramide", "perinorm"],
    "Pantoprazole": ["pantoprazole", "pan 40", "pantop"],
    "Omeprazole": ["omeprazole"],
    "Metformin": ["metformin", "glycomet"],
    "Amlodipine": ["amlodipine"],
    "Telmisartan": ["telmisartan"],
    "Losartan": ["losartan"],
    "Atorvastatin": ["atorvastatin"],
    "Rosuvastatin": ["rosuvastatin"],
    "Clopidogrel": ["clopidogrel"],
    "Levothyroxine": ["levothyroxine", "thyroxine", "thyronorm", "eltroxin"],
    "Sertraline": ["sertraline"],
    "Escitalopram": ["escitalopram"],
    "Fluoxetine": ["fluoxetine"],
    "Duloxetine": ["duloxetine"],
    "Methylcobalamin": ["methylcobalamin", "mecobalamin", "vitamin b12 supplement", "b12 tablets", "b12 tablet", "b12 injection"],
    "Vitamin D3": ["vitamin d3", "cholecalciferol", "vitamin d supplement", "vitamin d sachet"],
    "Magnesium": ["magnesium"],
    "Riboflavin": ["riboflavin"],
    "Cetirizine": ["cetirizine"],
    "Amoxicillin": ["amoxicillin"],
    "Azithromycin": ["azithromycin"],
    "Prednisolone": ["prednisolone", "steroid tablets"],
    "Donepezil": ["donepezil"],
    "Levodopa-Carbidopa": ["levodopa", "carbidopa", "syndopa"],
    "Ropinirole": ["ropinirole"],
    "Pramipexole": ["pramipexole"],
    "Baclofen": ["baclofen"],
    "Tizanidine": ["tizanidine"],
    "Melatonin": ["melatonin"],
    "Oral contraceptive pill": ["contraceptive pill", "birth control pill", "birth control pills"],
}

INVESTIGATIONS: dict[str, list[str]] = {
    "MRI Brain": ["mri brain", "mri of the brain", "brain mri", "mri of brain", "mri scan of the brain"],
    "MRI Spine": ["mri spine", "mri of the spine", "mri of the lower back", "mri lumbar", "mri cervical"],
    "MRI": ["mri"],
    "CT Brain": ["ct brain", "ct scan of the brain", "ct of the brain", "brain ct", "ct head"],
    "CT scan": ["ct scan", "cat scan"],
    "EEG": ["eeg", "electroencephalogram", "brain wave test"],
    "Nerve conduction study (NCV)": ["nerve conduction", "ncv", "ncs"],
    "EMG": ["emg", "electromyography"],
    "Complete blood count (CBC)": ["cbc", "complete blood count", "blood count", "hemogram", "haemogram"],
    "Blood sugar (FBS/PPBS)": ["blood sugar", "fasting sugar", "sugar test", "glucose test"],
    "HbA1c": ["hba1c", "a1c"],
    "Thyroid profile (TSH)": ["thyroid profile", "thyroid test", "tsh", "thyroid function"],
    "Vitamin B12 level": ["b12 level", "vitamin b12 level", "b12 test", "vitamin b12 test", "check your b12", "check b12"],
    "Vitamin D level": ["vitamin d level", "vitamin d test", "check your vitamin d"],
    "Lipid profile": ["lipid profile", "cholesterol test"],
    "Liver function test (LFT)": ["liver function", "lft"],
    "Kidney function test (KFT)": ["kidney function", "renal function", "kft", "creatinine"],
    "Serum electrolytes": ["electrolytes", "sodium level"],
    "ECG": ["ecg", "ekg", "electrocardiogram"],
    "X-ray": ["x-ray", "x ray", "xray"],
    "Ultrasound": ["ultrasound", "sonography"],
    "Carotid Doppler": ["carotid doppler", "doppler"],
    "Lumbar puncture (CSF)": ["lumbar puncture", "spinal tap", "csf"],
    "Visual field / Fundus exam": ["fundus", "eye check up", "eye checkup", "ophthalmology"],
}

EXAM_KEYWORDS = [
    "examination", "examine", "on exam", "reflex", "reflexes", "power", "plantar", "tone", "sensation",
    "cranial nerve", "cranial nerves", "gait", "romberg", "fundus", "fundi", "pupil", "pupils",
    "neck stiffness", "meningeal", "tenderness", "coordination", "finger nose", "finger-nose", "nystagmus",
    "dix hallpike", "dix-hallpike", "straight leg", "slr", "tinel", "phalen", "papilledema", "babinski",
    "muscle strength", "5 by 5", "5/5", "4 by 5", "4/5",
]

ADVICE_CUES = [
    "avoid", "reduce", "drink", "plenty of water", "hydrat", "sleep", "exercise", "walk", "yoga", "meditat",
    "maintain", "keep a", "diary", "don't skip", "do not skip", "limit", "cut down", "stop", "quit",
    "screen time", "regular meals", "caffeine", "stress", "rest", "physiotherapy", "posture", "diet",
    "if you get", "if you have", "emergency", "rush to", "immediately",
]

PRESCRIBE_CUES = [
    "prescrib", "i'll give", "i will give", "i am giving", "i'm giving", "start you on", "starting you on",
    "start", "take", "tablet", "tab ", "capsule", "syrup", "injection", "mg", "once a day", "twice a day",
    "at night", "at bedtime", "daily", "continue", "increase", "dose", "sos", "as needed", "when needed",
]

CURRENT_MED_CUES = [
    "i take", "i'm taking", "i am taking", "i have been taking", "i've been taking", "i was taking",
    "been taking", "i use", "i'm on", "i am on", "already on", "already taking", "taking", "currently on",
    "over the counter", "self medicat",
]

DIAGNOSIS_CUES = [
    "diagnos", "looks like", "look like", "seems like", "seem like", "suggestive of", "suggests",
    "consistent with", "likely", "probably", "most probably", "impression", "you have", "you are having",
    "suffering from", "this is", "it is", "it's a", "it is a", "sounds like", "classic", "typical",
    "my working", "i think", "i believe", "points to", "pointing to",
]

INVESTIGATION_CUES = [
    "get", "do", "order", "recommend", "advise", "need", "suggest", "test", "scan", "check", "done",
    "investigation", "rule out", "let's", "lets", "want", "would like", "require",
]

NEGATION_CUES = [
    "no ", "not ", "never", "denies", "deny", "denied", "without", "don't have", "do not have",
    "doesn't have", "haven't had", "have not had", "hasn't", "no history of", "negative for", "free of",
    "nothing like", "none", "neither", "nor ",
]

NUMBER_WORDS = {
    "a couple of": "2", "couple of": "2", "a few": "3", "few": "3", "several": "4",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "a": "1", "an": "1",
    "half": "0.5",
}

FREQ_PATTERNS: list[tuple[str, str]] = [
    (r"\btwice (?:a|per) day\b|\btwice daily\b|\bbd\b|\bbid\b|\bmorning and (?:night|evening)\b|\b2 times a day\b", "Twice daily (1-0-1)"),
    (r"\bthrice (?:a|per) day\b|\bthree times a day\b|\bthrice daily\b|\btds\b|\btid\b|\b3 times a day\b", "Thrice daily (1-1-1)"),
    (r"\bat night\b|\bat bedtime\b|\bbefore sleep\b|\bbefore bed\b|\bhs\b|\bin the night\b", "At night (0-0-1)"),
    (r"\bin the morning\b|\bevery morning\b", "Morning (1-0-0)"),
    (r"\bas needed\b|\bwhen needed\b|\bwhen required\b|\bsos\b|\bif needed\b|\bonly when\b|\bwhen you get\b|\bat the onset\b|\bat the start of\b|\bwhen you feel\b|\bwhenever\b", "SOS (as needed)"),
    (r"\bevery (\d+) hours\b", "Every {0} hours"),
    (r"\bonce a week\b|\bweekly\b", "Once weekly"),
    (r"\bonce (?:a|per|every) day\b|\bonce daily\b|\bod\b|\bdaily\b|\bevery day\b", "Once daily (1-0-0)"),
]

FOOD_PATTERNS = [
    (r"\bafter (?:food|meals?|breakfast|dinner|lunch|eating)\b", "After food"),
    (r"\bbefore (?:food|meals?|breakfast|dinner|lunch|eating)\b|\bempty stomach\b", "Before food"),
    (r"\bwith (?:food|meals?|milk)\b", "With food"),
]

DOCTOR_RE = re.compile(r"^\s*(dr\.?|doctor|physician|d)\s*[:\-]\s*", re.I)
PATIENT_RE = re.compile(r"^\s*(patient|pt\.?|p|attendant|relative|mother|father|wife|husband)\s*[:\-]\s*", re.I)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

@dataclass
class Sentence:
    text: str          # original text (evidence)
    norm: str          # lower-cased, number words -> digits, padded with spaces
    speaker: str       # "doctor" | "patient" | "unknown"


def _normalize(text: str) -> str:
    t = " " + text.lower().replace("’", "'").replace("`", "'") + " "
    t = re.sub(r"[–—]", "-", t)
    for word, digit in sorted(NUMBER_WORDS.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"(?<=[\s(]){re.escape(word)}(?=\s+(?:days?|weeks?|months?|years?|hours?|times?|minutes?|tablets?|mg|times))", digit, t)
    t = re.sub(r"\b(once|twice|thrice|times|per) 1 (day|week|month|hour)", r"\1 a \2", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _guess_speaker(text: str) -> str:
    low = text.lower()
    if text.strip().endswith("?"):
        return "doctor"
    doctor_markers = ["i'll prescribe", "i will prescribe", "i am prescribing", "let me examine", "on examination",
                      "your blood pressure", "your bp", "i'm going to", "we will", "we'll", "i want you to",
                      "i recommend", "i'd like you", "take this", "follow up", "come back", "diagnosis",
                      "your reflexes", "i'll start", "i will start", "let's do", "lets do", "you have"]
    patient_markers = ["i have been", "i've been", "i feel", "i am having", "i'm having", "my head", "it started",
                       "i get", "it hurts", "i can't", "i cannot", "doctor,", "sir,", "ma'am", "my mother",
                       "my father", "i take", "i'm taking", "i am taking", "thank you doctor", "good morning doctor", "thanks doctor"]
    d = sum(m in low for m in doctor_markers)
    p = sum(m in low for m in patient_markers)
    if d > p:
        return "doctor"
    if p > d:
        return "patient"
    return "unknown"


_DRUG_WORDS = sorted({f for fs in DRUGS.values() for f in fs if " " not in f and len(f) >= 6})
_COMMON_WORDS = {"examination", "propranolol", "prescribing", "starting", "continue", "medicine", "medicines",
                 "migraine", "patient", "headache", "headaches", "nauseous", "vomiting", "tablets", "tablet"}


@lru_cache(maxsize=4096)
def _fuzzy_drug(word: str) -> str | None:
    if len(word) < 6 or word in _COMMON_WORDS:
        return None
    match = difflib.get_close_matches(word, _DRUG_WORDS, n=1, cutoff=0.78)
    return match[0] if match and match[0] != word else None


def correct_drug_names(norm: str) -> str:
    """Fix speech-to-text misspellings of medicines (e.g. 'neproxen' -> 'naproxen', 'domperidun' -> 'domperidone')."""
    def fix(m: re.Match) -> str:
        return _fuzzy_drug(m.group(0)) or m.group(0)
    return re.sub(r"[a-z]{6,}", fix, norm)


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<!\bdr)(?<!\bmr)(?<!\bmrs)(?<!\bms)(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip(), flags=re.I)
    return [p.strip() for p in parts if p.strip()]


def assign_speakers(texts: list[str], prev_text: str = "", prev_speaker: str = "unknown") -> list[str]:
    """Heuristic diarization from conversational turn-taking (Whisper has no speaker labels).
    Questions -> doctor; the reply after a doctor's question -> patient; otherwise continue the
    current speaker. The doctor can click any label in the UI to correct it."""
    out: list[str] = []
    last_text, last = prev_text, prev_speaker
    for t in texts:
        sp = _guess_speaker(t)
        if sp == "unknown":
            if last == "doctor" and last_text.strip().endswith("?"):
                sp = "patient"
            elif last in ("doctor", "patient"):
                sp = last
        if sp == "doctor" and not t.strip().endswith("?") and last == "doctor" and last_text.strip().endswith("?"):
            # a statement right after a doctor's question is almost always the patient's answer
            if re.match(r"^\s*(yes|no|yeah|nope|i |i'm|my |it |about|around|sometimes|not)", t, re.I):
                sp = "patient"
        out.append(sp)
        last_text, last = t, sp
    return out


def split_sentences(transcript: str) -> list[Sentence]:
    """Split a transcript into sentences, keeping speaker labels when present."""
    sentences: list[Sentence] = []
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        speaker = "unknown"
        m = DOCTOR_RE.match(line)
        if m:
            speaker, line = "doctor", line[m.end():]
        else:
            m = PATIENT_RE.match(line)
            if m:
                speaker, line = "patient", line[m.end():]
        # keep decimals (37.5) and abbreviations like "Dr." intact
        parts = re.split(r"(?<!\bdr)(?<!\bmr)(?<!\bmrs)(?<!\bms)(?<=[.!?])\s+(?=[A-Z0-9\"'])", line, flags=re.I)
        for part in parts:
            part = part.strip()
            if len(part) < 2:
                continue
            spk = speaker if speaker != "unknown" else _guess_speaker(part)
            sentences.append(Sentence(text=part, norm=correct_drug_names(_normalize(part)), speaker=spk))
    return sentences


def _find_terms(norm: str, lexicon: dict[str, list[str]]) -> list[tuple[str, int, int]]:
    """Return (canonical, start, end) for lexicon hits, longest surface form wins, no overlaps."""
    hits: list[tuple[str, int, int]] = []
    taken: list[tuple[int, int]] = []
    forms = sorted(((f, canon) for canon, fs in lexicon.items() for f in fs), key=lambda x: -len(x[0]))
    for form, canon in forms:
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", norm):
            s, e = m.start(), m.end()
            if any(not (e <= ts or s >= te) for ts, te in taken):
                continue
            taken.append((s, e))
            hits.append((canon, s, e))
    hits.sort(key=lambda h: h[1])
    return hits


def _is_negated(norm: str, start: int) -> bool:
    window = norm[max(0, start - 45):start]
    # stop at clause boundaries so "no fever but headache" doesn't negate headache
    window = re.split(r"\bbut\b|\bhowever\b|\balthough\b|[,;]", window)[-1]
    return any(cue in window for cue in NEGATION_CUES)


def _any(norm: str, cues: list[str]) -> bool:
    return any(c in norm for c in cues)


def _dedupe(items: list[dict], key: str) -> list[dict]:
    seen: dict[str, dict] = {}
    for it in items:
        k = it[key].lower()
        if k not in seen:
            seen[k] = it
        else:  # merge missing details
            for kk, vv in it.items():
                if vv and not seen[k].get(kk):
                    seen[k][kk] = vv
    return list(seen.values())


DURATION_RE = re.compile(
    r"(?:for|since|from|past|last|about|around|nearly|almost|over)\s+(?:the\s+)?(?:past\s+|last\s+)?"
    r"(\d+(?:\.\d+)?)\s*(?:to\s*\d+\s*)?(hours?|days?|weeks?|months?|years?)"
    r"|(\d+(?:\.\d+)?)\s*(hours?|days?|weeks?|months?|years?)\s+(?:back|ago|now)"
    r"|since\s+(yesterday|last night|this morning|last week|last month|last year|childhood|morning)"
)


def _duration(norm: str) -> str:
    m = DURATION_RE.search(norm)
    if not m:
        return ""
    if m.group(1):
        return f"{m.group(1)} {m.group(2)}"
    if m.group(3):
        return f"{m.group(3)} {m.group(4)}"
    return f"since {m.group(5)}"


# --------------------------------------------------------------------------
# Field extractors
# --------------------------------------------------------------------------

def extract_patient(sents: list[Sentence]) -> dict:
    info = {"name": "", "age": "", "gender": ""}
    for s in sents:
        if not info["name"]:
            m = re.search(r"\b(?:my name is|i am|i'm|this is|name is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", s.text)
            if m and m.group(1).lower() not in {"doctor", "having", "taking", "feeling", "not", "fine", "here", "okay"}:
                info["name"] = m.group(1)
        if not info["age"]:
            m = re.search(r"\b(\d{1,3})\s*(?:-|\s)?(?:years?|yrs?)(?:\s*-?\s*old)?\b", s.norm)
            if m and ("old" in s.norm or "age" in s.norm or "i am" in s.norm or "i'm" in s.norm):
                info["age"] = m.group(1)
            m2 = re.search(r"\bage\s*(?:is|:)?\s*(\d{1,3})\b", s.norm)
            if not info["age"] and m2:
                info["age"] = m2.group(1)
        if not info["gender"]:
            if re.search(r"\b(woman|female|lady|girl|mrs\.?|ms\.?|pregnan|period|periods|menstrua)\b", s.norm):
                info["gender"] = "Female"
            elif re.search(r"\b(male|man|gentleman|boy|mr\.?)\b", s.norm) and "woman" not in s.norm:
                info["gender"] = "Male"
    return info


def extract_symptoms(sents: list[Sentence]) -> tuple[list[dict], list[dict]]:
    positives: list[dict] = []
    negatives: list[dict] = []
    for i, s in enumerate(sents):
        hits = _find_terms(s.norm, SYMPTOMS)
        if not hits:
            continue
        is_question = s.text.strip().endswith("?")
        if s.speaker == "doctor" and not is_question:
            continue  # doctor statements (warnings, explanations) are not patient complaints
        dur = _duration(s.norm)
        for canon, start, _ in hits:
            negated = _is_negated(s.norm, start)
            if is_question:
                # A doctor's question is confirmed / denied by the next patient answer.
                answer = next((a for a in sents[i + 1:i + 3] if a.speaker != "doctor" or not a.text.endswith("?")), None)
                if answer is None:
                    continue
                a = answer.norm.strip()
                if re.match(r"^(no|nope|not really|never|nah|no,|not at all)\b", a):
                    negatives.append({"symptom": canon, "evidence": f"{s.text} — {answer.text}"})
                elif re.match(r"^(yes|yeah|yep|yup|sometimes|often|haan|right|correct|a little|occasionally|definitely|actually yes)\b", a):
                    positives.append({"symptom": canon, "duration": _duration(answer.norm) or dur,
                                      "evidence": f"{s.text} — {answer.text}"})
                continue
            if negated:
                negatives.append({"symptom": canon, "evidence": s.text})
            else:
                positives.append({"symptom": canon, "duration": dur, "evidence": s.text})
    pos = _dedupe(positives, "symptom")
    pos_names = {p["symptom"].lower() for p in pos}
    neg = [n for n in _dedupe(negatives, "symptom") if n["symptom"].lower() not in pos_names]
    return pos, neg


def extract_hpi(sents: list[Sentence], complaints: list[dict]) -> str:
    """History of present illness: patient-side narrative sentences about the complaints."""
    descriptor = ["started", "begins", "begin", "starts", "since", "ago", "worse", "better", "relieved", "triggered",
                  "trigger", "side", "throbbing", "pulsating", "pressing", "band", "lasts", "lasting", "hours",
                  "episodes", "times a", "per month", "per week", "every", "night", "morning", "after",
                  "when i", "comes", "goes", "severe", "mild", "moderate", "scale", "out of 10"]
    picked: list[str] = []
    for s in sents:
        if s.speaker == "doctor" or s.text.endswith("?"):
            continue
        if _find_terms(s.norm, SYMPTOMS) or _any(s.norm, descriptor):
            if len(s.text.split()) >= 4:
                picked.append(s.text.rstrip(".") + ".")
    return " ".join(picked[:12])


def extract_history(sents: list[Sentence]) -> dict:
    pmh, family, social, allergies = [], [], [], []
    for i, s in enumerate(sents):
        n = s.norm
        is_question = s.text.strip().endswith("?")
        answer = sents[i + 1] if is_question and i + 1 < len(sents) else None
        ans_neg = bool(answer and re.match(r"^\s*(no|nope|never|not|none|nothing)\b", answer.norm))
        ans_pos = bool(answer and re.match(r"^\s*(yes|yeah|yep|haan|she|he|my|both|actually)\b", answer.norm))

        # family history
        fam = re.search(r"\b(mother|father|mom|dad|sister|brother|grandmother|grandfather|aunt|uncle|parents?|family)\b", n)
        conds = _find_terms(n, CONDITIONS)
        if fam and conds and not is_question:
            for canon, start, _ in conds:
                if not _is_negated(n, start):
                    family.append({"item": f"{canon} ({fam.group(1)})", "evidence": s.text})
            continue
        if is_question and conds and fam and answer and ans_pos:
            for canon, _, _ in conds:
                family.append({"item": f"{canon} ({fam.group(1)})", "evidence": f"{s.text} — {answer.text}"})
            continue

        # past medical history
        if conds:
            for canon, start, _ in conds:
                if canon == "Migraine" and not re.search(r"\b(history|diagnosed|had|known|past|before)\b", n):
                    continue
                if is_question:
                    if answer is None:
                        continue
                    if ans_neg:
                        pmh.append({"item": f"No {canon.lower()}", "evidence": f"{s.text} — {answer.text}", "negative": True})
                    elif ans_pos:
                        pmh.append({"item": canon, "evidence": f"{s.text} — {answer.text}"})
                elif _is_negated(n, start):
                    pmh.append({"item": f"No {canon.lower()}", "evidence": s.text, "negative": True})
                elif s.speaker != "doctor" or re.search(r"\b(history of|known case|k/c/o|diagnosed with)\b", n):
                    pmh.append({"item": canon, "evidence": s.text})

        # social history
        for habit, words in {"Smoking": ["smoke", "smoking", "cigarette", "bidi", "tobacco"],
                             "Alcohol": ["alcohol", "drink alcohol", "drinking", "beer", "whisky", "wine"],
                             "Caffeine": ["coffee", "tea", "caffeine", "cups"],
                             "Screen time": ["screen", "laptop", "computer", "phone"],
                             "Sleep": ["sleep", "hours of sleep", "sleeping"],
                             "Occupation": ["work as", "i'm a", "i am a", "job", "office", "software", "teacher"]}.items():
            if any(w in n for w in words) and s.speaker != "doctor" and not is_question:
                social.append({"item": habit, "detail": s.text, "evidence": s.text})
            elif any(w in n for w in words) and is_question and answer and habit in ("Smoking", "Alcohol"):
                social.append({"item": habit, "detail": answer.text, "evidence": f"{s.text} — {answer.text}"})

        # allergies
        m = re.search(r"allerg(?:y|ic)\s+(?:to\s+)?([a-z][a-z \-]+?)(?:[.,]|\band\b|$)", n)
        if re.search(r"\bno (?:known )?(?:drug )?allerg|not allergic|no allergies|don't have any allerg", n) or (
                is_question and "allerg" in n and ans_neg):
            allergies.append({"item": "No known drug allergies (NKDA)", "evidence": s.text if not answer else f"{s.text} — {answer.text}"})
        elif m and not is_question:
            allergies.append({"item": m.group(1).strip().title(), "evidence": s.text})

    def clean(lst, key="item"):
        return _dedupe(lst, key)

    merged: dict[str, dict] = {}
    for it in social:  # combine multiple remarks about the same habit
        cur = merged.setdefault(it["item"], {"item": it["item"], "detail": "", "evidence": it["evidence"]})
        if it["detail"] not in cur["detail"]:
            cur["detail"] = (cur["detail"] + " " + it["detail"]).strip()
    social = list(merged.values())

    return {"past_medical_history": clean(pmh), "family_history": clean(family),
            "social_history": clean(social), "allergies": clean(allergies)}


def extract_vitals(sents: list[Sentence]) -> dict:
    v = {"blood_pressure": "", "pulse": "", "temperature": "", "spo2": "", "respiratory_rate": "",
         "weight": "", "height": "", "blood_sugar": ""}
    ev: dict[str, str] = {}
    for s in sents:
        n = s.norm
        if not v["blood_pressure"]:
            m = re.search(r"(?:bp|blood pressure|pressure)[^0-9]{0,25}(\d{2,3})\s*(?:/|over|by|upon|slash)\s*(\d{2,3})", n)
            if m:
                v["blood_pressure"] = f"{m.group(1)}/{m.group(2)} mmHg"; ev["blood_pressure"] = s.text
        if not v["pulse"]:
            m = re.search(r"(?:pulse|heart rate|hr)[^0-9]{0,20}(\d{2,3})", n)
            if m:
                v["pulse"] = f"{m.group(1)} bpm"; ev["pulse"] = s.text
        if not v["temperature"]:
            m = re.search(r"(?:temperature|temp)[^0-9]{0,20}(\d{2,3}(?:\.\d)?)", n)
            if m:
                val = float(m.group(1))
                v["temperature"] = f"{m.group(1)} °{'F' if val > 50 else 'C'}"; ev["temperature"] = s.text
        if not v["spo2"]:
            m = re.search(r"(?:spo2|sp o2|oxygen saturation|oxygen level|saturation|oxygen)[^0-9]{0,20}(\d{2,3})", n)
            if m:
                v["spo2"] = f"{m.group(1)} %"; ev["spo2"] = s.text
        if not v["respiratory_rate"]:
            m = re.search(r"(?:respiratory rate|breathing rate|rr)[^0-9]{0,20}(\d{1,2})", n)
            if m:
                v["respiratory_rate"] = f"{m.group(1)} /min"; ev["respiratory_rate"] = s.text
        if not v["weight"]:
            m = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:kg|kgs|kilos|kilograms)\b", n)
            if m:
                v["weight"] = f"{m.group(1)} kg"; ev["weight"] = s.text
        if not v["height"]:
            m = re.search(r"(\d{3})\s*(?:cm|centimet)", n)
            if m:
                v["height"] = f"{m.group(1)} cm"; ev["height"] = s.text
        if not v["blood_sugar"]:
            m = re.search(r"(?:sugar|glucose|rbs|fbs)[^0-9]{0,20}(\d{2,3})", n)
            if m:
                v["blood_sugar"] = f"{m.group(1)} mg/dL"; ev["blood_sugar"] = s.text
    return {"values": v, "evidence": ev}


def extract_examination(sents: list[Sentence]) -> list[dict]:
    out = []
    for s in sents:
        if s.text.endswith("?"):
            continue
        if _any(s.norm, EXAM_KEYWORDS) and s.speaker != "patient":
            if re.search(r"\b(normal|intact|equal|reactive|brisk|absent|present|positive|negative|reduced|"
                         r"decreased|increased|weak|fine|good|stable|no |down ?going|flexor|extensor|steady|"
                         r"unsteady|\d ?(?:/|by) ?5|tender|stiff)", s.norm):
                out.append({"finding": s.text, "evidence": s.text})
    return _dedupe(out, "finding")


def extract_diagnosis(sents: list[Sentence]) -> list[dict]:
    out = []
    for s in sents:
        if s.text.endswith("?") or s.speaker == "patient":
            continue
        hits = _find_terms(s.norm, DIAGNOSES)
        if not hits:
            continue
        if not _any(s.norm, DIAGNOSIS_CUES):
            continue
        for canon, start, _ in hits:
            window = s.norm[max(0, start - 30):start]
            if re.search(r"\brule out\b|\bexclude\b|\bnot a\b|\bno sign of\b|\bunlikely\b|\bnot\b", window):
                out.append({"diagnosis": canon, "type": "Ruled out / differential", "evidence": s.text})
                continue
            kind = "Provisional"
            if re.search(r"\b(confirm|definite|clearly|this is|you have|diagnosis is|diagnosed)\b", s.norm):
                kind = "Primary"
            out.append({"diagnosis": canon, "type": kind, "evidence": s.text})
    # Prefer specific diagnoses over generic parents (e.g. "Migraine without aura" over "Migraine")
    names = [o["diagnosis"] for o in out]
    out = [o for o in out if not any(o["diagnosis"] != n and o["diagnosis"].lower() in n.lower() for n in names)]
    out = _dedupe(out, "diagnosis")
    out.sort(key=lambda o: {"Primary": 0, "Provisional": 1}.get(o["type"], 2))
    return out


def _parse_rx_segment(seg: str) -> dict:
    dose = ""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mg|mcg|microgram|g|gram|ml|units?|iu)\b", seg)
    if m:
        unit = {"microgram": "mcg", "gram": "g"}.get(m.group(2), m.group(2))
        dose = f"{m.group(1)} {unit}"
    form = ""
    fm = re.search(r"\b(tablet|tab|capsule|cap|syrup|injection|sachet|drops|spray|nasal spray|ointment|gel)\b", seg)
    if fm:
        form = {"tab": "Tablet", "cap": "Capsule"}.get(fm.group(1), fm.group(1).title())
    freq = ""
    for pat, label in FREQ_PATTERNS:
        fmm = re.search(pat, seg)
        if fmm:
            freq = label.format(*fmm.groups()) if fmm.groups() else label
            break
    food = ""
    for pat, label in FOOD_PATTERNS:
        if re.search(pat, seg):
            food = label
            break
    duration = ""
    dm = re.search(r"\bfor\s+(?:the\s+)?(?:next\s+)?(\d+)\s*(days?|weeks?|months?)\b", seg)
    if dm:
        duration = f"{dm.group(1)} {dm.group(2)}"
    max_dose = ""
    mm = re.search(r"(?:not more than|maximum of|max of|no more than|max)\s+(\d+)\s*(tablets?|doses?|times?)?", seg)
    if mm:
        max_dose = f"Max {mm.group(1)} {mm.group(2) or 'doses'} per day"
    return {"dose": dose, "form": form, "frequency": freq, "timing": food, "duration": duration, "notes": max_dose}


def extract_medications(sents: list[Sentence]) -> tuple[list[dict], list[dict]]:
    """Returns (prescription, current_medications)."""
    rx, current = [], []
    for s in sents:
        hits = _find_terms(s.norm, DRUGS)
        if not hits:
            continue
        n = s.norm
        is_current = (s.speaker == "patient" or _any(n, CURRENT_MED_CUES)) and not re.search(
            r"\b(i'll|i will|i am going to|i'm going to|i'm starting|start you|prescrib|give you)\b", n)
        is_rx = s.speaker != "patient" and not s.text.endswith("?") and _any(n, PRESCRIBE_CUES)
        for idx, (canon, start, end) in enumerate(hits):
            next_start = hits[idx + 1][1] if idx + 1 < len(hits) else len(n)
            seg = n[start:next_start]
            stop_m = re.search(r"\b(stop|discontinue|avoid|don't take|do not take|no more)\b", n[max(0, start - 40):start])
            details = _parse_rx_segment(seg)
            if stop_m and s.speaker != "patient":
                current.append({"drug": canon, "detail": "Advised to STOP", "evidence": s.text})
                continue
            if is_rx and not is_current:
                rx.append({"drug": canon, **details, "evidence": s.text})
            elif is_current or s.speaker == "patient":
                current.append({"drug": canon, "detail": " ".join(x for x in [details["dose"], details["frequency"]] if x),
                                "evidence": s.text})
            elif is_rx:
                rx.append({"drug": canon, **details, "evidence": s.text})
    rx = _dedupe(rx, "drug")
    stopped = {c["drug"] for c in current if c["detail"] == "Advised to STOP"}
    current = _dedupe([c for c in current if c["detail"] != "Advised to STOP"] +
                      [c for c in current if c["detail"] == "Advised to STOP"], "drug")
    for c in current:
        if c["drug"] in stopped and c["detail"] != "Advised to STOP":
            c["detail"] = (c["detail"] + " — advised to STOP").strip(" —")
    return rx, current


def extract_investigations(sents: list[Sentence]) -> list[dict]:
    out = []
    for s in sents:
        if s.speaker == "patient":
            continue
        hits = _find_terms(s.norm, INVESTIGATIONS)
        if not hits or not _any(s.norm, INVESTIGATION_CUES):
            continue
        for canon, start, _ in hits:
            if _is_negated(s.norm, start) and "rule out" not in s.norm:
                continue
            out.append({"test": canon, "evidence": s.text})
    names = [o["test"] for o in out]
    out = [o for o in out if not (o["test"] in ("MRI", "CT scan") and any(n.startswith(o["test"].split()[0]) and n != o["test"] for n in names))]
    return _dedupe(out, "test")


def extract_advice(sents: list[Sentence]) -> list[dict]:
    out = []
    for s in sents:
        if s.speaker == "patient" or s.text.endswith("?"):
            continue
        if _find_terms(s.norm, DRUGS) and not re.search(r"\bavoid|limit|don't|do not|stop\b", s.norm):
            continue
        if _any(s.norm, ADVICE_CUES) and len(s.text.split()) >= 4:
            if re.search(r"\b(follow up|come back|review|see you)\b", s.norm) and not _any(s.norm, ["avoid", "drink", "sleep", "if you"]):
                continue
            out.append({"advice": s.text, "evidence": s.text})
    return _dedupe(out, "advice")


def extract_follow_up(sents: list[Sentence]) -> dict:
    for s in reversed(sents):
        m = re.search(r"\b(?:follow[ -]?up|come back|see you|review|revisit|visit again|meet again|come again)\b[^.]*?"
                      r"(?:after|in|within)\s+(\d+)\s*(days?|weeks?|months?)", s.norm)
        if m:
            return {"when": f"After {m.group(1)} {m.group(2)}", "evidence": s.text}
        m = re.search(r"(?:after|in)\s+(\d+)\s*(days?|weeks?|months?)[^.]*\b(?:follow[ -]?up|come back|review|revisit|see me)", s.norm)
        if m:
            return {"when": f"After {m.group(1)} {m.group(2)}", "evidence": s.text}
    return {"when": "", "evidence": ""}


def build_summary(note: dict) -> str:
    p = note["patient"]
    who = ", ".join(x for x in [p.get("name"), f"{p['age']} y" if p.get("age") else "", p.get("gender")] if x)
    cc = "; ".join(f"{c['symptom']}{' × ' + c['duration'] if c.get('duration') else ''}" for c in note["chief_complaints"])
    dx = ", ".join(d["diagnosis"] for d in note["diagnosis"] if d["type"] != "Ruled out / differential")
    rx = "; ".join(" ".join(x for x in [r["drug"], r["dose"], r["frequency"], r["duration"]] if x) for r in note["prescription"])
    inv = ", ".join(i["test"] for i in note["investigations"])
    parts = []
    if who:
        parts.append(f"Patient: {who}.")
    if cc:
        parts.append(f"Presenting with {cc}.")
    if note["negative_findings"]:
        parts.append("Denies " + ", ".join(n["symptom"].lower() for n in note["negative_findings"]) + ".")
    vit = ", ".join(f"{k.replace('_', ' ').upper() if k in ('spo2',) else k.replace('_', ' ').title()} {v}"
                    for k, v in note["vitals"]["values"].items() if v)
    if vit:
        parts.append(f"Vitals: {vit}.")
    if dx:
        parts.append(f"Assessment: {dx}.")
    if rx:
        parts.append(f"Plan: {rx}.")
    if inv:
        parts.append(f"Investigations: {inv}.")
    if note["follow_up"]["when"]:
        parts.append(f"Follow-up: {note['follow_up']['when'].lower()}.")
    return " ".join(parts)


def extract(transcript: str) -> dict:
    sents = split_sentences(transcript)
    complaints, negatives = extract_symptoms(sents)
    rx, current = extract_medications(sents)
    note = {
        "patient": extract_patient(sents),
        "chief_complaints": complaints,
        "history_of_present_illness": extract_hpi(sents, complaints),
        "negative_findings": negatives,
        **extract_history(sents),
        "current_medications": current,
        "vitals": extract_vitals(sents),
        "examination": extract_examination(sents),
        "diagnosis": extract_diagnosis(sents),
        "investigations": extract_investigations(sents),
        "prescription": rx,
        "advice": extract_advice(sents),
        "follow_up": extract_follow_up(sents),
        "engine": "rules",
    }
    note["summary"] = build_summary(note)
    note["stats"] = {"sentences": len(sents), "doctor": sum(s.speaker == "doctor" for s in sents),
                     "patient": sum(s.speaker == "patient" for s in sents)}
    return note
