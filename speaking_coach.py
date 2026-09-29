# -*- coding: utf-8 -*-
"""
Speaking Coach — ผู้ช่วยฝึกพูดภาษาอังกฤษ (กรอบ IELTS Speaking)

วิธีรัน:   streamlit run speaking_coach.py

ภาพรวมการทำงาน (อ่านจากบนลงล่างได้เลย):
    1) CONFIG      — ตัวแปรที่แก้ได้ทั้งหมด
    2) DATABASE    — สร้าง/บันทึกลง SQLite
    3) AUDIO       — แปลงไฟล์เสียงเป็น WAV 16kHz mono ด้วย ffmpeg
    4) WHISPER     — ถอดเสียงเป็นข้อความ + เวลาของแต่ละคำ
    5) METRICS     — คำนวณความคล่อง (WPM, จุดหยุด, filler ฯลฯ)
    6) AZURE       — ให้คะแนนการออกเสียงราย phoneme (ไม่มี key ก็ใช้ Whisper แทน)
    7) CLAUDE      — AI examiner ให้ band + คำแนะนำเป็น JSON
    8) PIPELINE    — รวมทุกขั้นตอน: อัด → วิเคราะห์ → บันทึก
    9) UI          — หน้าจอ Streamlit (แท็บต่าง ๆ)
"""

import asyncio
import datetime as dt
import difflib
import hashlib
import json
import os
import random
import re
import sqlite3
import subprocess
import threading
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# =====================================================================
# 1) CONFIG — แก้ค่าตรงนี้ได้เลย
# =====================================================================
WHISPER_MODEL        = "small.en"      # tiny.en / base.en / small.en / medium.en (ใหญ่ = แม่นขึ้นแต่ช้าลง)
WHISPER_DEVICE       = "cpu"           # "cuda" ถ้ามี GPU
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_INITIAL_PROMPT = None          # ปล่อยว่างไว้ เพื่อไม่ให้ Whisper "เดาให้ถูก" จนกลบข้อผิดพลาดของเรา

CLAUDE_MODEL         = "claude-opus-5"
CLAUDE_EFFORT        = "medium"        # low / medium / high — สูง = คิดละเอียดขึ้นแต่ช้าและแพงขึ้น
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY")

PAUSE_THRESHOLD_SEC  = 0.6             # เงียบนานกว่านี้ = นับเป็น 1 จุดหยุด
LONG_PAUSE_SEC       = 2.0             # เงียบนานกว่านี้ = จุดหยุดยาว (แสดงเป็นสีแดง)
LOW_CONF_THRESHOLD   = 0.55            # Whisper มั่นใจต่ำกว่านี้ = "อาจออกเสียงไม่ชัด"
FILLER_WORDS         = ["um", "umm", "uh", "uhm", "ah", "er", "erm", "hmm", "like", "you know", "i mean",
                        "actually", "basically", "sort of", "kind of"]
TARGET_BAND          = 7.0
FEEDBACK_LANGUAGE    = "th"            # "th" = อธิบายเป็นภาษาไทย (ตัวอย่างยังเป็นอังกฤษ), "en" = อังกฤษล้วน
DATA_DIR             = Path(__file__).parent / "data"

# --- Azure Pronunciation Assessment ---
PRON_ENGINE          = "azure"         # "azure" | "whisper_only"  (ไม่มี key จะใช้ whisper อัตโนมัติ)
AZURE_SPEECH_KEY     = os.getenv("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION  = os.getenv("AZURE_SPEECH_REGION", "southeastasia")
AZURE_LANGUAGE       = "en-US"
AZURE_ENABLE_MISCUE  = True            # จับคำที่ข้าม/พูดเกิน (ใช้ได้เมื่อมีประโยคเป้าหมาย)
AZURE_ENABLE_PROSODY = True
PHONEME_ALPHABET     = "IPA"           # "IPA" | "SAPI"
LOW_PHONEME_SCORE    = 60              # phoneme ที่ได้ต่ำกว่านี้ = ต้องฝึก
AZURE_MONTHLY_BUDGET_MIN = 280         # เตือนเมื่อใช้ใกล้ครบโควตาฟรี (F0 ≈ 5 ชม./เดือน)

# --- เสียงตัวอย่าง (TTS) ---
TTS_VOICE            = "en-US-AriaNeural"
# =====================================================================

RECORDINGS_DIR = DATA_DIR / "recordings"
TTS_DIR = DATA_DIR / "tts"
DB_PATH = DATA_DIR / "coach.db"
for _d in (DATA_DIR, RECORDINGS_DIR, TTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# =====================================================================
# คลังคำถาม IELTS (แต่งขึ้นใหม่ ไม่ได้คัดลอกจากหนังสือ)
# =====================================================================
PART1_QUESTIONS = [
    "What do you do for work, and what does a typical day look like?",
    "What do you like most about your job?",
    "Tell me about the town or city where you grew up.",
    "How do you usually spend your weekends?",
    "Do you prefer working in the morning or in the evening? Why?",
    "How often do you use public transport?",
    "Is there a skill you would like to learn in the future?",
    "Do you enjoy cooking? Why or why not?",
    "What kind of music do you listen to when you want to relax?",
    "How has technology changed the way you communicate with friends?",
]

# Part 2 = cue card, Part 3 = คำถามต่อยอดจาก topic เดียวกัน
IELTS_TOPICS = {
    "A useful device": {
        "cue": "Describe a device or machine that you find very useful.",
        "bullets": ["what it is", "how you use it", "how often you use it",
                    "and explain why it is so useful to you"],
        "part3": [
            "How has technology in the home changed over the last twenty years?",
            "Do you think people rely too much on machines nowadays?",
            "What kinds of jobs might disappear because of automation?",
        ],
    },
    "A problem you solved": {
        "cue": "Describe a time when you solved a difficult problem at work or school.",
        "bullets": ["what the problem was", "when it happened", "how you solved it",
                    "and explain how you felt afterwards"],
        "part3": [
            "Is it better to solve problems alone or in a team?",
            "What problem-solving skills should schools teach children?",
            "Why do some people avoid dealing with problems?",
        ],
    },
    "A place you visited": {
        "cue": "Describe a place you visited that left a strong impression on you.",
        "bullets": ["where it was", "when you went there", "what you did there",
                    "and explain why you remember it so well"],
        "part3": [
            "How does tourism affect local communities?",
            "Why do some people prefer to travel alone?",
            "Should historical sites be open to large numbers of tourists?",
        ],
    },
    "Saving energy": {
        "cue": "Describe something you do to save energy or protect the environment.",
        "bullets": ["what you do", "when you started doing it", "how difficult it is",
                    "and explain why you think it matters"],
        "part3": [
            "Who should be responsible for reducing energy use: governments or individuals?",
            "How could cities be designed to use less electricity?",
            "Do you think renewable energy will fully replace fossil fuels?",
        ],
    },
    "A person who taught you": {
        "cue": "Describe a person who taught you something important.",
        "bullets": ["who this person is", "what they taught you", "how they taught it",
                    "and explain why it was important to you"],
        "part3": [
            "What makes a good teacher?",
            "Can people learn as well online as they can in a classroom?",
            "Should older workers be expected to keep learning new skills?",
        ],
    },
}

# ประโยคฝึกอ่านออกเสียง (Read-aloud) แยกตามจุดอ่อนที่คนไทยพบบ่อย
READ_ALOUD_SENTENCES = {
    "Final consonants": [
        "The transformer's rated voltage is three thousand volts.",
        "We checked the loads and asked for the test results last month.",
        "The cables were tested for six months before we used them.",
    ],
    "-ed / -s endings": [
        "We installed the panels and connected the motors yesterday.",
        "The engineer tested the breakers and recorded the readings.",
        "Three pumps and two fans stopped when the relay tripped.",
    ],
    "th sounds": [
        "I think the other three thermometers are over there.",
        "Both of them thought the method was worth the effort.",
    ],
    "r / l": [
        "The rated current of the relay is really low.",
        "Please collect the reports from the laboratory later.",
    ],
    "v / w": [
        "The voltage on the wire was very high, so we waited.",
        "We verified the values with a new meter every week.",
    ],
    "Consonant clusters": [
        "The strength of the switchgear structure is extremely important.",
        "Spread the instructions to the transformer crew first.",
    ],
}


# =====================================================================
# 2) DATABASE — SQLite
# =====================================================================
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, mode TEXT, part TEXT,
    question TEXT, audio_path TEXT, transcript TEXT, duration_sec REAL, wpm REAL,
    articulation_wpm REAL, n_pauses INTEGER, longest_pause REAL, mlr REAL,
    fillers_per_min REAL, low_conf_words TEXT, is_redo INTEGER DEFAULT 0,
    parent_session_id INTEGER);
CREATE TABLE IF NOT EXISTS feedback(
    session_id INTEGER, band_fc REAL, band_lr REAL, band_gra REAL, band_p REAL,
    band_overall REAL, json_raw TEXT);
CREATE TABLE IF NOT EXISTS drill_results(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, category TEXT,
    target TEXT, heard TEXT, correct INTEGER);
CREATE TABLE IF NOT EXISTS vocab(
    id INTEGER PRIMARY KEY AUTOINCREMENT, term TEXT, ipa TEXT, stress TEXT,
    example TEXT, source TEXT, ease REAL, interval_days INTEGER, due_date TEXT);
CREATE TABLE IF NOT EXISTS pron_scores(
    session_id INTEGER, accuracy REAL, fluency REAL, completeness REAL, prosody REAL,
    pron_score REAL, reference_text TEXT, is_scripted INTEGER, json_raw TEXT);
CREATE TABLE IF NOT EXISTS word_scores(
    session_id INTEGER, idx INTEGER, word TEXT, accuracy REAL, error_type TEXT);
CREATE TABLE IF NOT EXISTS phoneme_scores(
    session_id INTEGER, word_idx INTEGER, phoneme TEXT, accuracy REAL);
CREATE TABLE IF NOT EXISTS azure_usage(date TEXT, seconds REAL);
"""


def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)
    return conn


def db_save_session(mode, part, question, wav_path, transcript, m, is_redo, parent_id):
    with db_connect() as conn:
        cur = conn.execute(
            """INSERT INTO sessions(created_at, mode, part, question, audio_path, transcript,
               duration_sec, wpm, articulation_wpm, n_pauses, longest_pause, mlr,
               fillers_per_min, low_conf_words, is_redo, parent_session_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (dt.datetime.now().isoformat(timespec="seconds"), mode, part, question,
             str(wav_path), transcript, m["duration_sec"], m["wpm"], m["articulation_wpm"],
             m["n_pauses"], m["longest_pause"], m["mlr"], m["fillers_per_min"],
             json.dumps(m["low_conf_words"]), int(is_redo), parent_id))
        return cur.lastrowid


def db_save_azure(session_id, az):
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO pron_scores VALUES (?,?,?,?,?,?,?,?,?)",
            (session_id, az.get("accuracy"), az.get("fluency"), az.get("completeness"),
             az.get("prosody"), az.get("pron_score"), az.get("reference_text"),
             int(az["scripted"]), json.dumps(az["raw"])))
        for i, w in enumerate(az["words"]):
            conn.execute("INSERT INTO word_scores VALUES (?,?,?,?,?)",
                         (session_id, i, w["word"], w["accuracy"], w["error_type"]))
            for p in w["phonemes"]:
                conn.execute("INSERT INTO phoneme_scores VALUES (?,?,?,?)",
                             (session_id, i, p["phoneme"], p["accuracy"]))
        conn.execute("INSERT INTO azure_usage VALUES (?,?)",
                     (dt.date.today().isoformat(), az["seconds"]))


def db_save_feedback(session_id, fb):
    b = fb["band_estimate"]
    with db_connect() as conn:
        conn.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?,?)",
                     (session_id, b["fc"], b["lr"], b["gra"], b["p"], b["overall"],
                      json.dumps(fb, ensure_ascii=False)))


def azure_minutes_this_month():
    month = dt.date.today().strftime("%Y-%m")
    with db_connect() as conn:
        row = conn.execute("SELECT COALESCE(SUM(seconds),0) FROM azure_usage WHERE date LIKE ?",
                           (month + "%",)).fetchone()
    return row[0] / 60


def weakest_phonemes(limit=10, min_count=3):
    """รวมคะแนน phoneme จากทุก session → หาเสียงที่อ่อนที่สุด"""
    with db_connect() as conn:
        return pd.read_sql_query(
            """SELECT phoneme, ROUND(AVG(accuracy),1) AS avg_score, COUNT(*) AS times
               FROM phoneme_scores GROUP BY phoneme HAVING COUNT(*) >= ?
               ORDER BY avg_score ASC LIMIT ?""", conn, params=(min_count, limit))


# =====================================================================
# 3) AUDIO — บันทึกไฟล์ + แปลงเป็น WAV 16kHz 16-bit mono
# =====================================================================
def save_audio_as_wav(audio_bytes, original_name, mode):
    """เก็บไฟล์ต้นฉบับชั่วคราว แล้วแปลงเป็น WAV มาตรฐาน (ทั้ง Whisper และ Azure ชอบฟอร์แมตนี้)"""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = Path(original_name).suffix or ".wav"
    src = RECORDINGS_DIR / f"{stamp}_{mode}_raw{ext}"
    dst = RECORDINGS_DIR / f"{stamp}_{mode}.wav"
    src.write_bytes(audio_bytes)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(dst)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg แปลงไฟล์ไม่สำเร็จ: {proc.stderr.strip()}")
    src.unlink(missing_ok=True)
    return dst


def tts_to_file(text):
    """สร้างเสียงตัวอย่างด้วย edge-tts (เก็บ cache ไว้ ไม่ต้องสร้างซ้ำ)"""
    path = TTS_DIR / (hashlib.md5(f"{TTS_VOICE}|{text}".encode()).hexdigest() + ".mp3")
    if not path.exists():
        import edge_tts
        asyncio.run(edge_tts.Communicate(text, TTS_VOICE).save(str(path)))
    return path


# =====================================================================
# 4) WHISPER — ถอดเสียง + เวลาของแต่ละคำ
# =====================================================================
@st.cache_resource(show_spinner="กำลังโหลดโมเดล Whisper (ครั้งแรกจะดาวน์โหลดสักครู่)...")
def load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)


def transcribe(wav_path):
    """คืนค่า (ข้อความทั้งหมด, list ของคำ, ความยาวไฟล์วินาที)
    แต่ละคำ = {"word", "start", "end", "prob"}"""
    model = load_whisper()
    segments, info = model.transcribe(
        str(wav_path),
        language="en",
        word_timestamps=True,
        initial_prompt=WHISPER_INITIAL_PROMPT,
        condition_on_previous_text=False,   # ลดการ "แต่งประโยคให้สวย" จากบริบทก่อนหน้า
        vad_filter=False,                   # ไม่ตัดช่วงเงียบ เพราะเราต้องวัดจุดหยุด
        temperature=0.0,
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"word": w.word.strip(), "start": w.start, "end": w.end,
                          "prob": w.probability})
    text = " ".join(w["word"] for w in words)
    return text, words, info.duration


# =====================================================================
# 5) METRICS — ความคล่อง
# =====================================================================
def normalize(word):
    return re.sub(r"[^a-z']", "", word.lower())


def compute_metrics(words, duration_sec):
    n = len(words)
    empty = dict(duration_sec=duration_sec, n_words=0, wpm=0, articulation_wpm=0, n_pauses=0,
                 longest_pause=0, mean_pause=0, mlr=0, n_fillers=0, fillers_per_min=0,
                 filler_counts={}, low_conf_words=[], filler_idx=set(), pause_after={})
    if n == 0:
        return empty

    # ช่วงเวลาพูด: ตั้งแต่คำแรกถึงคำสุดท้าย (ไม่นับเงียบก่อนเริ่ม/หลังจบ)
    speaking_span = max(words[-1]["end"] - words[0]["start"], 0.1)

    # จุดหยุด = ช่องว่างระหว่างคำที่ยาวกว่า PAUSE_THRESHOLD_SEC
    pause_after = {}                       # index ของคำ → ความยาวช่วงเงียบหลังคำนั้น
    for i in range(n - 1):
        gap = words[i + 1]["start"] - words[i]["end"]
        if gap >= PAUSE_THRESHOLD_SEC:
            pause_after[i] = gap
    pauses = list(pause_after.values())
    total_pause = sum(pauses)

    # Filler words (รองรับทั้งคำเดียว เช่น "um" และสองคำ เช่น "you know")
    tokens = [normalize(w["word"]) for w in words]
    single = {f for f in FILLER_WORDS if " " not in f}
    double = {f for f in FILLER_WORDS if " " in f}
    filler_idx, filler_counts = set(), {}
    for i, t in enumerate(tokens):
        if i + 1 < n and f"{t} {tokens[i + 1]}" in double:
            key = f"{t} {tokens[i + 1]}"
            filler_idx.update({i, i + 1})
        elif t in single and i not in filler_idx:
            key = t
            filler_idx.add(i)
        else:
            continue
        filler_counts[key] = filler_counts.get(key, 0) + 1

    minutes = speaking_span / 60
    n_fillers = sum(filler_counts.values())
    low_conf = [w["word"] for w in words if w["prob"] < LOW_CONF_THRESHOLD]

    return dict(
        duration_sec=round(duration_sec, 1),
        n_words=n,
        wpm=round(n / minutes, 1),                                         # Speech rate
        articulation_wpm=round(n / max(speaking_span - total_pause, 0.1) * 60, 1),  # เฉพาะช่วงที่พูดจริง
        n_pauses=len(pauses),
        longest_pause=round(max(pauses, default=0), 2),
        mean_pause=round(total_pause / len(pauses), 2) if pauses else 0,
        mlr=round(n / (len(pauses) + 1), 1),                               # Mean length of run
        n_fillers=n_fillers,
        fillers_per_min=round(n_fillers / minutes, 1),
        filler_counts=filler_counts,
        low_conf_words=low_conf,
        filler_idx=filler_idx,
        pause_after=pause_after,
    )


# =====================================================================
# 6) AZURE — Pronunciation Assessment (มี fallback เมื่อไม่มี key)
# =====================================================================
def azure_available():
    if PRON_ENGINE != "azure" or not AZURE_SPEECH_KEY:
        return False, "ยังไม่ได้ตั้งค่า AZURE_SPEECH_KEY — ใช้ Whisper ประเมินการออกเสียงแทน (แม่นน้อยกว่า)"
    try:
        import azure.cognitiveservices.speech  # noqa: F401
    except ImportError:
        return False, "ยังไม่ได้ติดตั้ง azure-cognitiveservices-speech — ใช้ Whisper แทน"
    return True, ""


def assess_pronunciation(wav_path, reference_text=None, audio_seconds=0.0):
    """ส่งเสียงให้ Azure ประเมิน
    - มี reference_text = โหมด Scripted (อ่านตามประโยค) → ได้ Completeness + miscue
    - ไม่มี          = โหมด Unscripted (พูดอิสระ)
    คืนค่า dict: ok, accuracy, fluency, completeness, prosody, pron_score, words[...]
    ถ้าใช้ไม่ได้ → {"ok": False, "reason": "..."}"""
    ok, reason = azure_available()
    if not ok:
        return {"ok": False, "reason": reason}

    import azure.cognitiveservices.speech as speechsdk

    speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)
    speech_config.speech_recognition_language = AZURE_LANGUAGE
    audio_config = speechsdk.audio.AudioConfig(filename=str(wav_path))

    pa_config = speechsdk.PronunciationAssessmentConfig(
        reference_text=reference_text or "",
        grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
        granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
        enable_miscue=bool(reference_text) and AZURE_ENABLE_MISCUE,
    )
    pa_config.phoneme_alphabet = PHONEME_ALPHABET
    if AZURE_ENABLE_PROSODY:
        pa_config.enable_prosody_assessment()

    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
    pa_config.apply_to(recognizer)

    # ใช้ continuous recognition ทุกกรณี: เสียงสั้นก็ได้ผลเท่า recognize_once และเสียงยาวไม่ถูกตัด
    results, errors, done = [], [], threading.Event()

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            results.append(json.loads(evt.result.properties.get(
                speechsdk.PropertyId.SpeechServiceResponse_JsonResult)))

    def on_canceled(evt):
        details = evt.cancellation_details
        if details.reason == speechsdk.CancellationReason.Error:
            errors.append(details.error_details)
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(lambda evt: done.set())
    recognizer.start_continuous_recognition()
    done.wait(timeout=max(60, audio_seconds * 3))
    recognizer.stop_continuous_recognition()

    if errors:
        return {"ok": False, "reason": f"Azure error: {errors[0]} — ใช้ Whisper แทน"}
    if not results:
        return {"ok": False, "reason": "Azure ไม่ได้ยินเสียงพูดในไฟล์นี้ — ใช้ Whisper แทน"}

    # รวมผลทุก segment (ถ่วงน้ำหนักตามจำนวนคำ)
    keys = {"accuracy": "AccuracyScore", "fluency": "FluencyScore",
            "completeness": "CompletenessScore", "prosody": "ProsodyScore",
            "pron_score": "PronScore"}
    sums = {k: 0.0 for k in keys}
    weights = {k: 0 for k in keys}
    words = []
    for res in results:
        best = res["NBest"][0]
        seg_words = best.get("Words", [])
        weight = max(len(seg_words), 1)
        overall = best.get("PronunciationAssessment", {})
        for k, azure_key in keys.items():
            if azure_key in overall:
                sums[k] += overall[azure_key] * weight
                weights[k] += weight
        for w in seg_words:
            wpa = w.get("PronunciationAssessment", {})
            words.append({
                "word": w["Word"],
                "accuracy": wpa.get("AccuracyScore"),
                "error_type": wpa.get("ErrorType", "None"),
                "phonemes": [{"phoneme": p["Phoneme"],
                              "accuracy": p.get("PronunciationAssessment", {}).get("AccuracyScore")}
                             for p in w.get("Phonemes", [])],
            })

    out = {k: (round(sums[k] / weights[k], 1) if weights[k] else None) for k in keys}
    out.update(ok=True, scripted=bool(reference_text), reference_text=reference_text,
               words=words, raw=results, seconds=audio_seconds)
    return out


def whisper_pron_fallback(words, reference_text=None):
    """ใช้แทน Azure: เทียบ transcript กับประโยคเป้าหมาย (ถ้ามี) + ดูคำที่ Whisper ไม่มั่นใจ"""
    if not reference_text:
        return [{"word": w["word"], "status": "low" if w["prob"] < LOW_CONF_THRESHOLD else "ok"}
                for w in words]
    ref = [normalize(t) for t in reference_text.split()]
    ref_display = reference_text.split()
    heard = [normalize(w["word"]) for w in words]
    out = []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, ref, heard).get_opcodes():
        if op == "equal":
            for k in range(a2 - a1):
                low = words[b1 + k]["prob"] < LOW_CONF_THRESHOLD
                out.append({"word": ref_display[a1 + k], "status": "low" if low else "ok"})
        if op in ("replace", "delete"):
            for k in range(a1, a2):
                out.append({"word": ref_display[k], "status": "wrong" if op == "replace" else "omitted"})
        if op in ("replace", "insert"):
            for k in range(b1, b2):
                out.append({"word": words[k]["word"], "status": "inserted"})
    return out


# =====================================================================
# 7) CLAUDE — AI examiner
# =====================================================================
FEEDBACK_SCHEMA = {
    "type": "object",
    "properties": {
        "band_estimate": {
            "type": "object",
            "properties": {k: {"type": "number"} for k in ["fc", "lr", "gra", "p", "overall"]},
            "required": ["fc", "lr", "gra", "p", "overall"],
            "additionalProperties": False,
        },
        "top_3_fixes": {"type": "array", "items": {"type": "string"}},
        "grammar_errors": {"type": "array", "items": {
            "type": "object",
            "properties": {"said": {"type": "string"}, "better": {"type": "string"},
                           "why": {"type": "string"}},
            "required": ["said", "better", "why"], "additionalProperties": False}},
        "vocab_upgrades": {"type": "array", "items": {
            "type": "object",
            "properties": {"said": {"type": "string"}, "upgrade": {"type": "string"},
                           "example": {"type": "string"}},
            "required": ["said", "upgrade", "example"], "additionalProperties": False}},
        "pronunciation_tips": {"type": "array", "items": {"type": "string"}},
        "model_answer_band7": {"type": "string"},
        "redo_focus": {"type": "string"},
    },
    "required": ["band_estimate", "top_3_fixes", "grammar_errors", "vocab_upgrades",
                 "pronunciation_tips", "model_answer_band7", "redo_focus"],
    "additionalProperties": False,
}

EXAMINER_PROMPT = """You are an experienced IELTS Speaking examiner and pronunciation coach
for a Thai native speaker who works as an electrical engineer. Target band: {target}.

Input:
- Part: {part}
- Question: {question}
- Transcript (from speech recognition, may contain errors): {transcript}
- Metrics: WPM={wpm}, pauses>{pause_th}s={n_pauses}, longest pause={longest}s,
  mean length of run={mlr} words, fillers/min={fpm}
- Words the recognizer was unsure about (possible pronunciation issues): {low_conf}
- Azure pronunciation scores (0-100, may be absent): {azure}

Tasks:
1. Estimate band scores (0.5 steps) for Fluency & Coherence (fc), Lexical Resource (lr),
   Grammatical Range & Accuracy (gra), Pronunciation (p) and overall. If Azure scores are
   absent, the Pronunciation band is only an estimate from recognizer confidence — say so.
2. Give the 3 highest-impact fixes, most important first.
3. List grammar errors (said / better / short reason).
4. Suggest vocabulary upgrades natural for spoken English (not overly formal).
5. Give practical pronunciation tips for the weakest sounds/words (tongue and lip position).
6. Write a Band-7 model answer that keeps the user's own ideas.
7. Give ONE focus for the redo attempt.

{lang_rule}"""


def get_ai_feedback(part, question, transcript, m, az):
    """ส่ง transcript + metrics + คะแนน Azure ให้ Claude → ได้ JSON feedback"""
    if not ANTHROPIC_API_KEY:
        return {"error": "ยังไม่ได้ตั้งค่า ANTHROPIC_API_KEY จึงข้าม AI feedback"}
    try:
        import anthropic
    except ImportError:
        return {"error": "ยังไม่ได้ติดตั้งแพ็กเกจ anthropic"}

    if az and az.get("ok"):
        low_words = sorted([w for w in az["words"] if w["accuracy"] is not None],
                           key=lambda w: w["accuracy"])[:8]
        low_ph = sorted([p for w in az["words"] for p in w["phonemes"] if p["accuracy"] is not None],
                        key=lambda p: p["accuracy"])[:10]
        azure_txt = (f"accuracy={az['accuracy']}, fluency={az['fluency']}, prosody={az['prosody']}; "
                     f"lowest words={[(w['word'], w['accuracy']) for w in low_words]}; "
                     f"lowest phonemes (IPA)={[(p['phoneme'], p['accuracy']) for p in low_ph]}")
    else:
        azure_txt = "absent"

    lang_rule = ("Write all explanations in Thai. Keep every English example, correction and the "
                 "model answer in English." if FEEDBACK_LANGUAGE == "th"
                 else "Write everything in English.")

    prompt = EXAMINER_PROMPT.format(
        target=TARGET_BAND, part=part, question=question, transcript=transcript,
        wpm=m["wpm"], pause_th=PAUSE_THRESHOLD_SEC, n_pauses=m["n_pauses"],
        longest=m["longest_pause"], mlr=m["mlr"], fpm=m["fillers_per_min"],
        low_conf=", ".join(m["low_conf_words"]) or "none", azure=azure_txt, lang_rule=lang_rule)

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    try:
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            output_config={"effort": CLAUDE_EFFORT,
                           "format": {"type": "json_schema", "schema": FEEDBACK_SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.APIConnectionError:
        return {"error": "เชื่อมต่อ Claude API ไม่ได้ (เช็กอินเทอร์เน็ต)"}
    except anthropic.RateLimitError:
        return {"error": "เรียก Claude API ถี่เกินไป รอสักครู่แล้วลองใหม่"}
    except anthropic.APIStatusError as e:
        return {"error": f"Claude API error {e.status_code}: {e.message}"}

    if resp.stop_reason == "refusal":
        return {"error": "Claude ปฏิเสธคำขอนี้ ลองใหม่อีกครั้ง"}
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "อ่าน JSON จาก Claude ไม่ได้", "raw": text}


# =====================================================================
# 8) PIPELINE — รวมทุกขั้นตอนในฟังก์ชันเดียว
# =====================================================================
def analyze_recording(audio_bytes, filename, mode, part="", question="",
                      reference_text=None, use_ai=False, parent_id=None):
    """อัด/อัปโหลด → WAV → Whisper → metrics → Azure → (Claude) → บันทึก DB
    คืนค่า dict ที่เอาไปแสดงผลได้เลย"""
    wav = save_audio_as_wav(audio_bytes, filename, mode)
    transcript, words, duration = transcribe(wav)
    m = compute_metrics(words, duration)
    session_id = db_save_session(mode, part, question, wav, transcript, m,
                                 is_redo=parent_id is not None, parent_id=parent_id)

    az = assess_pronunciation(wav, reference_text, duration)
    if az["ok"]:
        db_save_azure(session_id, az)

    fb = None
    if use_ai:
        fb = get_ai_feedback(part or mode, question or "(free talk)", transcript, m, az)
        if "error" not in fb:
            db_save_feedback(session_id, fb)

    return dict(session_id=session_id, wav=wav, transcript=transcript, words=words,
                metrics=m, azure=az, feedback=fb, reference_text=reference_text)


# =====================================================================
# 9) UI — ส่วนแสดงผล
# =====================================================================
def html_transcript(words, m):
    """ไฮไลต์: filler = พื้นเหลือง, คำไม่มั่นใจ = ตัวแดง, จุดหยุด = ‖"""
    parts = []
    for i, w in enumerate(words):
        word = w["word"]
        if i in m["filler_idx"]:
            parts.append(f"<span style='background:#ffe066;color:#000;border-radius:3px'>{word}</span>")
        elif w["prob"] < LOW_CONF_THRESHOLD:
            parts.append(f"<span style='color:#e03131;font-weight:600' "
                         f"title='ความมั่นใจ {w['prob']:.2f}'>{word}</span>")
        else:
            parts.append(word)
        gap = m["pause_after"].get(i)
        if gap:
            color = "#e03131" if gap >= LONG_PAUSE_SEC else "#868e96"
            parts.append(f"<span style='color:{color};font-weight:700' title='{gap:.1f}s'>‖</span>")
    return "<div style='font-size:1.15rem;line-height:2'>" + " ".join(parts) + "</div>"


def html_azure_words(words):
    """คะแนนรายคำ: เขียว ≥80, เหลือง 60–79, แดง <60, คำที่ข้าม = ขีดฆ่า, คำเกิน = ตัวเอียง"""
    parts = []
    for w in words:
        et, acc = w["error_type"], w["accuracy"]
        if et == "Omission":
            parts.append(f"<s style='color:#868e96'>{w['word']}</s>")
        elif et == "Insertion":
            parts.append(f"<i style='color:#868e96'>{w['word']}</i>")
        else:
            color = "#2f9e44" if (acc or 0) >= 80 else "#f08c00" if (acc or 0) >= 60 else "#e03131"
            parts.append(f"<span style='color:{color};font-weight:600' title='{acc}'>{w['word']}</span>")
    return "<div style='font-size:1.2rem;line-height:2'>" + " ".join(parts) + "</div>"


def html_fallback_words(items):
    style = {"ok": "color:#2f9e44", "low": "color:#f08c00;font-weight:600",
             "wrong": "color:#e03131;font-weight:700", "omitted": "color:#868e96;text-decoration:line-through",
             "inserted": "color:#868e96;font-style:italic"}
    parts = [f"<span style='{style[i['status']]}'>{i['word']}</span>" for i in items]
    return "<div style='font-size:1.2rem;line-height:2'>" + " ".join(parts) + "</div>"


def show_fluency(res):
    m = res["metrics"]
    st.audio(str(res["wav"]))
    if m["n_words"] == 0:
        st.warning("ไม่ได้ยินเสียงพูดเลย ลองอัดใหม่ใกล้ไมค์ขึ้น")
        return
    c = st.columns(6)
    c[0].metric("WPM", m["wpm"], help="คำต่อนาที (นับตั้งแต่คำแรกถึงคำสุดท้าย) — IELTS band 7 มักอยู่ราว 120–160")
    c[1].metric("Articulation", m["articulation_wpm"], help="คำต่อนาที เฉพาะช่วงที่พูดจริง (ตัดช่วงเงียบออก)")
    c[2].metric("จุดหยุด", m["n_pauses"], help=f"จำนวนช่วงเงียบ > {PAUSE_THRESHOLD_SEC}s")
    c[3].metric("หยุดนานสุด", f"{m['longest_pause']}s")
    c[4].metric("MLR", m["mlr"], help="Mean length of run: เฉลี่ยกี่คำต่อการหยุด 1 ครั้ง — ยิ่งสูงยิ่งคล่อง")
    c[5].metric("Filler/นาที", m["fillers_per_min"])

    st.markdown("**Transcript** — <span style='background:#ffe066;color:#000'>&nbsp;filler&nbsp;</span> "
                "· <span style='color:#e03131'>อาจออกเสียงไม่ชัด</span> · ‖ = จุดหยุด "
                "(<span style='color:#e03131'>‖</span> = หยุดยาว)", unsafe_allow_html=True)
    st.markdown(html_transcript(res["words"], m), unsafe_allow_html=True)
    if m["filler_counts"]:
        st.caption("Filler ที่ใช้: " + ", ".join(f"{k} ×{v}" for k, v in m["filler_counts"].items()))


def show_pronunciation(res, key):
    az = res["azure"]
    st.subheader("🔊 การออกเสียง")
    if not az["ok"]:
        st.info(az["reason"])
        if res["reference_text"]:
            st.caption("เขียว = ถูก · ส้ม = ไม่ชัด · แดง = ได้ยินเป็นคำอื่น · ขีดฆ่า = หายไป · เอียง = พูดเกิน")
        st.markdown(html_fallback_words(whisper_pron_fallback(res["words"], res["reference_text"])),
                    unsafe_allow_html=True)
        return

    c = st.columns(4)
    c[0].metric("Accuracy", az["accuracy"])
    c[1].metric("Fluency", az["fluency"])
    c[2].metric("Completeness", az["completeness"] if az["scripted"] else "—",
                help="มีเฉพาะโหมดอ่านตามประโยค")
    c[3].metric("Prosody", az["prosody"], help="จังหวะ/ทำนองเสียง")
    st.caption("เขียว ≥ 80 · ส้ม 60–79 · แดง < 60 · ขีดฆ่า = คำที่ข้าม · ตัวเอียง = คำที่พูดเกิน")
    st.markdown(html_azure_words(az["words"]), unsafe_allow_html=True)

    # เลือกคำ → ดู phoneme ทีละตัว + ฟังเสียงตัวอย่าง
    scored = [w for w in az["words"] if w["phonemes"]]
    if scored:
        labels = [f"{i + 1}. {w['word']} ({w['accuracy']})" for i, w in enumerate(scored)]
        worst = min(range(len(scored)), key=lambda i: scored[i]["accuracy"] or 0)
        pick = st.selectbox("ดูเสียงย่อย (phoneme) ของคำ:", range(len(scored)), index=worst,
                            format_func=lambda i: labels[i], key=f"ph_{key}")
        w = scored[pick]
        df = pd.DataFrame(w["phonemes"])
        df["ต้องฝึก"] = df["accuracy"].apply(lambda a: "⚠️" if (a or 0) < LOW_PHONEME_SCORE else "")
        col1, col2 = st.columns([2, 1])
        col1.dataframe(df, hide_index=True, use_container_width=True)
        if col2.button(f"🔈 ฟัง \"{w['word']}\"", key=f"tts_{key}"):
            try:
                col2.audio(str(tts_to_file(w["word"])))
            except Exception as e:
                col2.warning(f"สร้างเสียงไม่ได้: {e}")

    used = azure_minutes_this_month()
    if used > AZURE_MONTHLY_BUDGET_MIN * 0.8:
        st.warning(f"⚠️ ใช้ Azure ไปแล้ว {used:.0f} นาทีในเดือนนี้ (งบ {AZURE_MONTHLY_BUDGET_MIN} นาที)")


def show_feedback(fb):
    if fb is None:
        return
    st.subheader("🧑‍🏫 AI Examiner")
    if "error" in fb:
        st.warning(fb["error"])
        return
    b = fb["band_estimate"]
    c = st.columns(5)
    for col, (label, k) in zip(c, [("Fluency", "fc"), ("Lexical", "lr"), ("Grammar", "gra"),
                                   ("Pronunciation*", "p"), ("Overall", "overall")]):
        col.metric(label, b[k])
    st.caption("* band เป็นค่าประมาณจาก AI ใช้ดูแนวโน้ม ไม่ใช่คะแนนสอบจริง")

    st.markdown("**3 เรื่องที่ควรแก้ก่อน**")
    for i, fix in enumerate(fb["top_3_fixes"], 1):
        st.markdown(f"{i}. {fix}")
    if fb["grammar_errors"]:
        st.markdown("**ไวยากรณ์**")
        st.dataframe(pd.DataFrame(fb["grammar_errors"]).rename(
            columns={"said": "ที่พูด", "better": "ควรพูด", "why": "เหตุผล"}),
            hide_index=True, use_container_width=True)
    if fb["vocab_upgrades"]:
        st.markdown("**อัปเกรดคำศัพท์**")
        st.dataframe(pd.DataFrame(fb["vocab_upgrades"]).rename(
            columns={"said": "ที่พูด", "upgrade": "ใช้แทน", "example": "ตัวอย่าง"}),
            hide_index=True, use_container_width=True)
    if fb["pronunciation_tips"]:
        st.markdown("**เคล็ดลับการออกเสียง**")
        for tip in fb["pronunciation_tips"]:
            st.markdown(f"- {tip}")
    with st.expander("📝 คำตอบตัวอย่าง Band 7 (ใช้ไอเดียของคุณเอง)"):
        st.write(fb["model_answer_band7"])
    st.success(f"🎯 **โฟกัสตอนพูดรอบสอง:** {fb['redo_focus']}")


def compare_table(before, after):
    """ตารางเทียบ ก่อน / หลัง Re-do"""
    def row(r):
        m, az, fb = r["metrics"], r["azure"], r["feedback"] or {}
        return {"WPM": m["wpm"], "Filler/นาที": m["fillers_per_min"], "จุดหยุด": m["n_pauses"],
                "MLR": m["mlr"], "Azure Pron": az.get("pron_score") if az["ok"] else None,
                "Band overall": fb.get("band_estimate", {}).get("overall")}
    df = pd.DataFrame({"รอบแรก": row(before), "Re-do": row(after)})
    df["เปลี่ยนแปลง"] = df["Re-do"] - df["รอบแรก"]
    return df


def audio_picker(key):
    """อัดเสียงจากไมค์ หรืออัปโหลดไฟล์ → คืน (bytes, ชื่อไฟล์) หรือ None"""
    rec = st.audio_input("🎙️ กดเพื่ออัดเสียง", key=f"rec_{key}")
    up = st.file_uploader("หรืออัปโหลดไฟล์เสียง", type=["wav", "m4a", "mp3", "ogg", "webm"],
                          key=f"up_{key}")
    src = rec or up
    return (src.getvalue(), src.name or "audio.wav") if src else None


def countdown(seconds, label):
    """นาฬิกานับถอยหลังบนหน้าจอ (ทำงานในเบราว์เซอร์)"""
    components.html(f"""
    <div id="t" style="font:600 26px sans-serif;color:#1c7ed6"></div>
    <script>
      let s = {seconds}; const el = document.getElementById('t');
      function tick() {{
        if (s <= 0) {{ el.textContent = '{label}: หมดเวลา!'; el.style.color = '#e03131'; return; }}
        el.textContent = '{label}: ' + Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
        s--; setTimeout(tick, 1000);
      }}
      tick();
    </script>""", height=45)


def run_with_spinner(**kwargs):
    with st.spinner("กำลังวิเคราะห์... (ถอดเสียง → วัดความคล่อง → ประเมินการออกเสียง → AI)"):
        try:
            return analyze_recording(**kwargs)
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาด: {e}")
            return None


def redo_section(state_key, mode, part, question, use_ai):
    """ส่วน Re-do: พูดคำถามเดิมอีกครั้ง แล้วเทียบผล"""
    first = st.session_state.get(state_key)
    if not first:
        return
    st.divider()
    st.header("🔁 Re-do — พูดอีกรอบ (ตรงนี้คือจุดที่เรียนรู้จริง)")
    if first["feedback"] and "redo_focus" in first["feedback"]:
        st.info(f"🎯 โฟกัส: {first['feedback']['redo_focus']}")
    audio = audio_picker(f"{state_key}_redo")
    if audio and st.button("วิเคราะห์รอบ Re-do", type="primary", key=f"btn_{state_key}_redo"):
        st.session_state[state_key + "_redo"] = run_with_spinner(
            audio_bytes=audio[0], filename=audio[1], mode=mode, part=part, question=question,
            use_ai=use_ai, parent_id=first["session_id"])
    redo = st.session_state.get(state_key + "_redo")
    if redo:
        st.subheader("📊 ก่อน vs หลัง")
        st.dataframe(compare_table(first, redo), use_container_width=True)
        show_fluency(redo)
        show_pronunciation(redo, f"{state_key}_redo")
        show_feedback(redo["feedback"])


# ---------------------------- แท็บต่าง ๆ ----------------------------
def tab_free_talk():
    st.markdown("พูดเรื่องอะไรก็ได้ 1–2 นาที แล้วดูว่าพูดคล่องแค่ไหน")
    topic = st.text_input("หัวข้อที่จะพูด (ไม่บังคับ)", placeholder="เช่น My job as an electrical engineer")
    use_ai = st.checkbox("ขอ feedback จาก AI examiner ด้วย", value=bool(ANTHROPIC_API_KEY), key="free_ai")
    audio = audio_picker("free")
    if audio and st.button("วิเคราะห์", type="primary", key="btn_free"):
        st.session_state["free"] = run_with_spinner(
            audio_bytes=audio[0], filename=audio[1], mode="free_talk", question=topic, use_ai=use_ai)
        st.session_state.pop("free_redo", None)
    res = st.session_state.get("free")
    if res:
        show_fluency(res)
        show_pronunciation(res, "free")
        show_feedback(res["feedback"])
        redo_section("free", "free_talk", "", topic, use_ai)


def tab_ielts():
    part = st.radio("เลือก Part", ["Part 1", "Part 2", "Part 3"], horizontal=True)
    topic_names = list(IELTS_TOPICS)

    # สุ่มคำถามใหม่เมื่อเปลี่ยน Part หรือกดปุ่ม
    if st.session_state.get("ielts_part") != part or st.button("🎲 สุ่มคำถามใหม่"):
        st.session_state["ielts_part"] = part
        st.session_state["ielts_topic"] = random.choice(topic_names)
        st.session_state["ielts_q1"] = random.choice(PART1_QUESTIONS)
        st.session_state["prep_started"] = False
        for k in ("ielts", "ielts_redo"):
            st.session_state.pop(k, None)
    topic = IELTS_TOPICS[st.session_state["ielts_topic"]]

    if part == "Part 1":
        question = st.session_state["ielts_q1"]
        st.markdown(f"### ❓ {question}")
        st.caption("ตอบสั้น ๆ ประมาณ 20–30 วินาที: ตอบตรง ๆ + เหตุผล + ตัวอย่าง")
    elif part == "Part 2":
        question = topic["cue"]
        st.markdown(f"### 🗂️ {question}\nYou should say:\n" +
                    "\n".join(f"- {b}" for b in topic["bullets"]))
        st.caption("เตรียม 1 นาที (จดโน้ตได้) แล้วพูด 1–2 นาที")
        st.text_area("โน้ตของคุณ", key="p2_notes", height=100)
        c1, c2 = st.columns(2)
        if c1.button("⏱️ เริ่มเตรียม 60 วินาที"):
            st.session_state["prep_started"] = "prep"
        if c2.button("🎤 เริ่มพูด (จับเวลา 2 นาที)"):
            st.session_state["prep_started"] = "talk"
        if st.session_state.get("prep_started") == "prep":
            countdown(60, "เวลาเตรียม")
        elif st.session_state.get("prep_started") == "talk":
            countdown(120, "เวลาพูด")
    else:
        st.caption(f"ต่อยอดจากหัวข้อ Part 2: {st.session_state['ielts_topic']}")
        question = st.selectbox("คำถาม", topic["part3"])
        st.markdown(f"### 💬 {question}")
        st.caption("ตอบ 40–60 วินาที: ให้ความเห็น + เหตุผล + ตัวอย่าง + มองอีกมุม")

    use_ai = st.checkbox("ขอ feedback จาก AI examiner", value=bool(ANTHROPIC_API_KEY), key="ielts_ai")
    audio = audio_picker("ielts")
    if audio and st.button("วิเคราะห์คำตอบ", type="primary", key="btn_ielts"):
        st.session_state["ielts"] = run_with_spinner(
            audio_bytes=audio[0], filename=audio[1], mode="ielts", part=part, question=question,
            use_ai=use_ai)
        st.session_state.pop("ielts_redo", None)
    res = st.session_state.get("ielts")
    if res:
        show_fluency(res)
        show_pronunciation(res, "ielts")
        show_feedback(res["feedback"])
        redo_section("ielts", "ielts", part, question, use_ai)


def tab_pronunciation():
    st.markdown("**Read-aloud:** อ่านประโยคเป้าหมาย → ได้คะแนนการออกเสียงรายคำ/ราย phoneme")
    ok, reason = azure_available()
    if not ok:
        st.info(reason)
    cat = st.selectbox("หมวดที่อยากฝึก", list(READ_ALOUD_SENTENCES))
    sentence = st.selectbox("ประโยค", READ_ALOUD_SENTENCES[cat])
    custom = st.text_input("หรือพิมพ์ประโยคเอง")
    target = custom.strip() or sentence
    st.markdown(f"### 📖 {target}")
    if st.button("🔈 ฟังตัวอย่าง"):
        try:
            st.audio(str(tts_to_file(target)))
        except Exception as e:
            st.warning(f"สร้างเสียงไม่ได้: {e}")

    audio = audio_picker("pron")
    if audio and st.button("ให้คะแนน", type="primary", key="btn_pron"):
        st.session_state["pron"] = run_with_spinner(
            audio_bytes=audio[0], filename=audio[1], mode="read_aloud", part=cat,
            question=target, reference_text=target)
    res = st.session_state.get("pron")
    if res:
        st.audio(str(res["wav"]))
        st.caption(f"Whisper ได้ยิน: “{res['transcript']}”")
        show_pronunciation(res, "pron")

    st.divider()
    st.subheader("🎯 10 เสียงที่อ่อนที่สุด (สะสมทุก session)")
    weak = weakest_phonemes()
    if weak.empty:
        st.caption("ยังไม่มีข้อมูล — ต้องใช้ Azure และฝึกสักพักก่อน")
    else:
        st.dataframe(weak, hide_index=True, use_container_width=True)


def tab_progress():
    with db_connect() as conn:
        df = pd.read_sql_query(
            """SELECT s.*, f.band_overall, f.band_fc, f.band_lr, f.band_gra, f.band_p,
                      p.pron_score
               FROM sessions s LEFT JOIN feedback f ON f.session_id = s.id
               LEFT JOIN pron_scores p ON p.session_id = s.id ORDER BY s.id""", conn)
    if df.empty:
        st.info("ยังไม่มีข้อมูล ลองฝึกสัก session ก่อน")
        return

    df["date"] = pd.to_datetime(df["created_at"]).dt.date
    days = sorted(set(df["date"]), reverse=True)
    streak, day = 0, dt.date.today()
    while day in days:
        streak += 1
        day -= dt.timedelta(days=1)
    c = st.columns(3)
    c[0].metric("🔥 Streak", f"{streak} วัน")
    c[1].metric("เวลาพูดสะสม", f"{df['duration_sec'].sum() / 60:.0f} นาที")
    c[2].metric("จำนวน session", len(df))

    daily = df.groupby("date")[["wpm", "fillers_per_min", "mlr", "band_overall", "pron_score"]].mean()
    st.markdown("**ความเร็วและความคล่อง (เฉลี่ยรายวัน)**")
    st.line_chart(daily[["wpm", "mlr"]])
    st.markdown("**Filler ต่อนาที** (ยิ่งต่ำยิ่งดี)")
    st.line_chart(daily[["fillers_per_min"]])
    if daily["band_overall"].notna().any():
        st.markdown("**Band ประมาณการ**")
        st.line_chart(df.groupby("date")[["band_fc", "band_lr", "band_gra", "band_p"]].mean())
    if daily["pron_score"].notna().any():
        st.markdown("**คะแนนการออกเสียง (Azure)**")
        st.line_chart(daily[["pron_score"]])

    st.download_button("⬇️ Export CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "speaking_progress.csv", "text/csv")


def main():
    st.set_page_config(page_title="Speaking Coach", page_icon="🎙️", layout="wide")
    st.title("🎙️ Speaking Coach")
    st.caption("พูดเยอะ → ได้ feedback เร็ว → พูดซ้ำ (Re-do) → เห็นพัฒนาการ")

    with st.sidebar:
        st.header("สถานะระบบ")
        st.write("Whisper:", WHISPER_MODEL)
        st.write("Claude:", "✅ พร้อม" if ANTHROPIC_API_KEY else "❌ ไม่มี API key")
        st.write("Azure:", "✅ พร้อม" if azure_available()[0] else "❌ ใช้ Whisper แทน")
        if azure_available()[0]:
            st.write(f"Azure เดือนนี้: {azure_minutes_this_month():.1f} / {AZURE_MONTHLY_BUDGET_MIN} นาที")

    tabs = st.tabs(["🗣️ Free talk", "📝 IELTS Mock", "🔊 Pronunciation",
                    "🎧 Shadowing", "📚 Vocab", "📈 Progress"])
    with tabs[0]:
        tab_free_talk()
    with tabs[1]:
        tab_ielts()
    with tabs[2]:
        tab_pronunciation()
    with tabs[3]:
        st.info("🚧 Phase 4 — Shadowing + Intonation (ยังไม่ได้ทำ)")
    with tabs[4]:
        st.info("🚧 Phase 5 — คลังคำศัพท์ + Spaced repetition (ยังไม่ได้ทำ)")
    with tabs[5]:
        tab_progress()


if __name__ == "__main__":
    main()
