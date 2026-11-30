import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extractor  # noqa: E402

SAMPLE = (Path(__file__).resolve().parents[1] / "samples" / "neurology_migraine.txt").read_text(encoding="utf-8")


def names(items, key):
    return [i[key] for i in items]


def test_full_neurology_sample():
    n = extractor.extract(SAMPLE)
    assert n["patient"]["name"] == "Priya Sharma"
    assert n["patient"]["age"] == "34"
    cc = {c["symptom"]: c["duration"] for c in n["chief_complaints"]}
    assert cc["Headache"] == "3 months"
    assert {"Nausea", "Vomiting", "Photophobia"} <= set(cc)
    assert "Weakness" not in cc  # mentioned only in the doctor's red-flag warning
    assert {"Visual aura", "Fever"} <= set(names(n["negative_findings"], "symptom"))
    assert names(n["diagnosis"], "diagnosis")[0] == "Migraine without aura"
    rx = {r["drug"]: r for r in n["prescription"]}
    assert rx["Propranolol"]["dose"] == "20 mg"
    assert rx["Propranolol"]["frequency"].startswith("Twice daily")
    assert rx["Propranolol"]["duration"] == "3 months"
    assert rx["Naproxen"]["frequency"].startswith("SOS")
    assert "Paracetamol" not in rx  # patient's existing medicine, doctor said stop
    assert "STOP" in n["current_medications"][0]["detail"]
    assert n["vitals"]["values"]["blood_pressure"] == "122/80 mmHg"
    assert n["vitals"]["values"]["pulse"] == "78 bpm"
    assert set(names(n["investigations"], "test")) == {"MRI Brain", "Complete blood count (CBC)", "Thyroid profile (TSH)"}
    assert n["follow_up"]["when"] == "After 4 weeks"
    assert names(n["allergies"], "item") == ["No known drug allergies (NKDA)"]
    assert "Migraine (mother)" in names(n["family_history"], "item")
    # every list item carries evidence for doctor verification
    for sec in ("chief_complaints", "diagnosis", "prescription", "investigations"):
        assert all(i["evidence"] for i in n[sec])


def test_number_words_and_asr_misspellings():
    t = ("Patient: I've had dizziness for two weeks.\n"
         "Doctor: Take neproxen 250 mg twice a day for five days. Start betahistine 16 mg thrice daily after food.")
    n = extractor.extract(t)
    assert n["chief_complaints"][0]["duration"] == "2 weeks"
    rx = {r["drug"]: r for r in n["prescription"]}
    assert rx["Naproxen"]["duration"] == "5 days"
    assert rx["Betahistine"]["frequency"].startswith("Thrice")
    assert rx["Betahistine"]["timing"] == "After food"


def test_speaker_assignment_from_turn_taking():
    texts = ["What brings you here today?", "My head hurts for a week.", "It gets worse at night.",
             "Any vomiting?", "No.", "I am prescribing sumatriptan 50 mg."]
    assert extractor.assign_speakers(texts) == ["doctor", "patient", "patient", "doctor", "patient", "doctor"]


def test_negation_scope():
    n = extractor.extract("Patient: No fever but I have a bad headache since yesterday.")
    assert names(n["chief_complaints"], "symptom") == ["Headache"]
    assert names(n["negative_findings"], "symptom") == ["Fever"]


def test_empty_transcript():
    n = extractor.extract("")
    assert n["chief_complaints"] == [] and n["prescription"] == []


def test_spelled_out_units_from_whisper():
    n = extractor.extract("Doctor: I am prescribing propranolol 20 milligrams twice a day for three months.")
    r = n["prescription"][0]
    assert (r["drug"], r["dose"], r["duration"]) == ("Propranolol", "20 mg", "3 months")
    assert extractor.assign_speakers(["Any fever?", "No.", "Thank you, Doctor."])[-1] == "patient"
