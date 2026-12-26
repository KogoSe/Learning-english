# -*- coding: utf-8 -*-
"""
Speaking Coach — ผู้ช่วยฝึกพูดภาษาอังกฤษ (ชีวิตประจำวัน + การทำงาน, IELTS เป็นโมดูลเสริม)

วิธีรัน:   python -m streamlit run speaking_coach.py

ภาพรวมการทำงาน (อ่านจากบนลงล่างได้เลย):
    1) CONFIG      — ตัวแปรที่แก้ได้ทั้งหมด + คลังวลี / scenario / minimal pairs
    2) DATABASE    — SQLite, คลังวลี, SRS (SM-2), error log, เลเวล
    3) AUDIO       — แปลงเสียงเป็น WAV 16kHz mono (ffmpeg), TTS (edge-tts), pitch (numpy)
    4) WHISPER     — ถอดเสียงเป็นข้อความ + เวลาของแต่ละคำ
    5) METRICS     — ความคล่อง (WPM, จุดหยุด, MLR, filler)
    6) AZURE       — คะแนนการออกเสียงราย phoneme (ไม่มี key ก็ใช้ Whisper แทน)
    7) AI          — Claude หรือ Ollama (ฟรี): ตัดสิน Recall, role-play, feedback, drill
    8) PIPELINE    — อัด → วิเคราะห์ → บันทึก
    9) UI          — แท็บ Today / Phrases / Role-play / Pronunciation / Shadowing & 4/3/2 /
                     Free talk / IELTS / Progress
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

# --- AI (LLM) ---
# "auto"   = ใช้ Claude ถ้ามี key, ไม่มีก็ลอง Ollama (ฟรี รันในเครื่อง), ไม่มีทั้งคู่ = ปิดส่วน AI
# "claude" / "ollama" / "none" = บังคับเลือก
LLM_PROVIDER         = "auto"
CLAUDE_MODEL         = "claude-opus-5"      # งานที่ต้องละเอียด: IELTS examiner, feedback หลัง role-play
CLAUDE_EFFORT        = "medium"             # low / medium / high — สูง = คิดละเอียดขึ้นแต่ช้าและแพงขึ้น
CLAUDE_MODEL_FAST    = "claude-haiku-5-5"   # งานที่เรียกบ่อย: ตัดสินโหมด Recall, คู่สนทนา role-play (ถูกมาก)
CLAUDE_EFFORT_FAST   = "low"
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY")
OLLAMA_URL           = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")   # ollama pull qwen2.5:7b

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
TTS_VOICE_PARTNER    = "en-US-GuyNeural"    # เสียงคู่สนทนาใน role-play
TTS_RATE_BY_LEVEL    = {1: "-20%", 2: "-10%", 3: "+0%", 4: "+0%", 5: "+5%"}

# --- Phrase trainer / SRS ---
NEW_PHRASES_PER_DAY  = 7
PHRASE_MIX           = {"at_level": 0.7, "above": 0.2, "error_log": 0.1}
RECALL_FUZZY_OK      = 0.80            # ไม่มี AI: คำตรงกับวลีอ้างอิง ≥ 80% = ผ่าน
LEARNED_INTERVAL_DAYS = 21             # ทบทวนห่างกันถึงกี่วัน = นับว่า "ใช้ได้แล้ว"

# --- Role-play ---
ROLEPLAY_TURNS_BY_LEVEL = {1: 3, 2: 5, 3: 8, 4: 10, 5: 12}
ROLEPLAY_INTERRUPT_FROM_LEVEL = 4

# --- Level engine ---
START_LEVEL          = 2               # เลเวลเริ่มต้น (เปลี่ยนได้ที่แถบด้านซ้าย)
PROMOTE_WINDOW       = 7               # ดู 7 session ล่าสุด
PROMOTE_REQUIRED     = 5               # ต้องผ่าน 5 ครั้ง
LEVEL_KPI = {
    1: {"azure_accuracy": 70, "recall_rate": 0.70},
    2: {"wpm": 100, "mlr": 4.5, "max_pause": 3.0},
    3: {"wpm": 120, "mlr": 6.0, "fillers_per_min": 4},
    4: {"azure_accuracy": 85, "wpm": 130, "mlr": 7.0},
    5: {"azure_prosody": 85, "wpm": 140, "mlr": 8.0},
}
ERROR_REPEAT_THRESHOLD = 3             # error ชนิดเดียวกันเกิดกี่ครั้ง → แนะนำให้สร้าง drill
FOUR32_USE_AZURE     = False           # 4/3/2 ยาว 9 นาที — ปิด Azure ไว้เพื่อประหยัดโควตาฟรี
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

# ---------------------------------------------------------------------
# คลังวลีเริ่มต้น (Phrase trainer) — หมวด: [(English, คำใบ้ภาษาไทย, เลเวล), ...]
# id จะเป็น p001, p002, ... ตามลำดับ (อย่าสลับลำดับ ไม่งั้นประวัติ SRS จะผิดวลี — เพิ่มต่อท้ายได้)
# ---------------------------------------------------------------------
SEED_PHRASES = {
    "A1 ทักทาย / Small talk": [
        ("How's your week going?", "สัปดาห์นี้เป็นไงบ้าง", 1),
        ("Have you been busy lately?", "ช่วงนี้ยุ่งไหม", 1),
        ("What did you get up to over the weekend?", "สุดสัปดาห์ทำอะไรมาบ้าง", 2),
        ("It's been a while! How have you been?", "ไม่เจอกันนานเลย เป็นไงบ้าง", 1),
        ("I'd better get going. Talk to you later.", "ต้องไปแล้ว ไว้คุยกันใหม่", 2),
        ("Nice talking to you.", "ยินดีที่ได้คุยด้วย", 1),
    ],
    "A2 ร้านอาหาร / ซื้อของ": [
        ("Could I get ___, please?", "ขอ ___ หน่อยครับ", 1),
        ("What do you recommend?", "แนะนำอะไรดีครับ", 1),
        ("Could we have the bill, please?", "ขอเช็คบิลครับ", 1),
        ("I think there's a mistake with my order.", "คิดว่าออเดอร์ผิดนะครับ", 2),
        ("Do you have this in a different size?", "มีไซซ์อื่นไหม", 1),
        ("I'm just looking, thanks.", "ดูเฉย ๆ ครับ ขอบคุณ", 1),
    ],
    "A3 ขอความช่วยเหลือ / เดินทาง": [
        ("Excuse me, could you help me with something?", "ขอโทษครับ ช่วยอะไรหน่อยได้ไหม", 1),
        ("How do I get to ___ from here?", "จากตรงนี้ไป ___ ยังไง", 1),
        ("Is it within walking distance?", "เดินไปได้ไหม", 2),
        ("I have a reservation under the name ___.", "จองไว้ในชื่อ ___ ครับ", 1),
        ("The air conditioning in my room isn't working.", "แอร์ในห้องไม่ทำงาน", 2),
        ("Would it be possible to check out a bit later?", "ขอเช็คเอาท์ช้าหน่อยได้ไหม", 2),
    ],
    "A4 โทรศัพท์ / นัดหมาย": [
        ("I'd like to make an appointment for ___.", "อยากนัด ___ ครับ", 1),
        ("Is ___ available on Thursday?", "วันพฤหัส ___ ว่างไหม", 1),
        ("Could I reschedule my appointment?", "ขอเลื่อนนัดได้ไหม", 2),
        ("Sorry, the line is breaking up.", "ขอโทษครับ สัญญาณขาด ๆ หาย ๆ", 2),
    ],
    "B1 ประชุม: เปิด / แนะนำตัว": [
        ("Thanks for joining. Shall we get started?", "ขอบคุณที่เข้าร่วม เริ่มกันเลยไหม", 2),
        ("I'm ___, the electrical engineer on this project.", "ผม ___ วิศวกรไฟฟ้าของโปรเจกต์นี้", 1),
        ("The purpose of today's meeting is to ___.", "ประชุมวันนี้มีเป้าหมายเพื่อ ___", 2),
        ("Let's go through the agenda first.", "ไล่วาระก่อนนะครับ", 2),
    ],
    "B2 แสดงความเห็น / เห็นด้วย / แย้ง": [
        ("In my opinion, ___.", "ผมคิดว่า ___", 1),
        ("I completely agree with you.", "เห็นด้วยเลยครับ", 1),
        ("That makes sense.", "ฟังดูมีเหตุผล", 1),
        ("I see your point, but ___.", "เข้าใจที่พูดนะ แต่ ___", 2),
        ("I'm not sure that works, because ___.", "ไม่แน่ใจว่าจะได้ผล เพราะ ___", 2),
        ("I'd look at it a bit differently.", "ผมมองต่างไปนิดหน่อย", 3),
        ("That's a fair point, but we also need to consider ___.", "ก็จริง แต่เราต้องคิดถึง ___ ด้วย", 3),
    ],
    "B3 ขอให้อธิบาย / ยืนยันความเข้าใจ": [
        ("Sorry, could you say that again?", "ขอโทษครับ พูดอีกทีได้ไหม", 1),
        ("Could you speak a little more slowly?", "พูดช้าลงหน่อยได้ไหม", 1),
        ("Just to make sure I understand, you mean ___?", "ขอเช็คว่าเข้าใจถูก หมายถึง ___ ใช่ไหม", 2),
        ("What exactly do you mean by ___?", "___ หมายถึงอะไรแน่ครับ", 2),
        ("Could you give me an example?", "ยกตัวอย่างได้ไหม", 2),
    ],
    "B4 พูดแทรก / ขอเวลา / กลับเข้าเรื่อง": [
        ("Can I just add something here?", "ขอเสริมนิดนึงได้ไหม", 2),
        ("Sorry to cut in, but ___.", "ขอโทษที่ขัดนะครับ แต่ ___", 3),
        ("Can I finish my point first?", "ขอพูดให้จบก่อนได้ไหม", 3),
        ("Let's get back to ___.", "กลับมาที่เรื่อง ___ กัน", 3),
        ("Maybe we can take this offline.", "เรื่องนี้ไว้คุยกันนอกรอบดีไหม", 3),
    ],
    "B5 สรุป / มอบหมายงาน / ปิดประชุม": [
        ("So, to sum up, ___.", "สรุปคือ ___", 2),
        ("Who's going to take care of ___?", "ใครจะรับผิดชอบเรื่อง ___", 2),
        ("I'll send the updated drawings by Friday.", "จะส่งแบบอัปเดตภายในวันศุกร์", 2),
        ("Let's follow up on this next week.", "สัปดาห์หน้ามาติดตามเรื่องนี้กัน", 2),
        ("Does anyone have any other questions?", "มีใครมีคำถามอื่นไหม", 1),
    ],
    "B6 รายงานสถานะ / ติดตามงาน": [
        ("We're on track to finish by ___.", "เป็นไปตามแผน น่าจะเสร็จภายใน ___", 2),
        ("We're running a bit behind schedule.", "ช้ากว่าแผนนิดหน่อย", 2),
        ("I'm calling to follow up on ___.", "โทรมาติดตามเรื่อง ___ ครับ", 2),
        ("When can we expect ___?", "___ น่าจะได้เมื่อไหร่", 2),
        ("Just a quick update on ___.", "ขออัปเดตสั้น ๆ เรื่อง ___", 2),
        ("We're still waiting for ___ from ___.", "ยังรอ ___ จาก ___ อยู่", 2),
    ],
    "B7 ปัญหา / ขอโทษ / ขอความช่วยเหลือ": [
        ("Sorry for the delay.", "ขอโทษที่ล่าช้า", 1),
        ("We've run into a problem with ___.", "เจอปัญหาเรื่อง ___", 2),
        ("Would it be possible to extend the deadline to ___?", "ขอขยาย deadline เป็น ___ ได้ไหม", 3),
        ("Could you give me a hand with ___?", "ช่วยเรื่อง ___ หน่อยได้ไหม", 2),
        ("Let me check and get back to you.", "ขอเช็คก่อนแล้วจะแจ้งกลับ", 2),
        ("That's my mistake. I'll fix it today.", "ผมพลาดเอง จะแก้ให้วันนี้", 2),
    ],
    "C1 อธิบายระบบ / เรื่องเทคนิค": [
        ("Let me walk you through the single line diagram.", "ขอไล่ single line diagram ให้ดูนะครับ", 3),
        ("Basically, the system works like this: ___.", "โดยหลักแล้วระบบทำงานแบบนี้ ___", 2),
        ("To put it simply, ___.", "พูดง่าย ๆ คือ ___", 2),
        ("The main reason is that ___.", "เหตุผลหลักคือ ___", 2),
        ("In other words, ___.", "อีกนัยหนึ่งคือ ___", 3),
        ("If one unit fails, the backup takes over automatically.", "ถ้าตัวหนึ่งเสีย ตัวสำรองจะทำงานแทนอัตโนมัติ", 3),
        ("This feeds power from ___ to ___.", "ตัวนี้จ่ายไฟจาก ___ ไป ___", 2),
        ("It's sized based on the maximum load.", "ขนาดคิดจากโหลดสูงสุด", 3),
    ],
    "C2 ยืนยัน spec / ต่อรอง": [
        ("We can't compromise on this, because ___.", "เรื่องนี้ยอมไม่ได้ เพราะ ___", 3),
        ("That's a requirement, not a preference.", "อันนี้เป็นข้อกำหนด ไม่ใช่แค่ความชอบ", 4),
        ("Could you explain why you're proposing this change?", "ช่วยอธิบายได้ไหมว่าทำไมเสนอเปลี่ยน", 3),
        ("We'd need to see the test reports before we can accept it.", "ต้องดู test report ก่อนถึงจะรับได้", 3),
        ("What would that mean for the cost and schedule?", "แล้วจะกระทบค่าใช้จ่ายและเวลายังไง", 3),
        ("I'm open to alternatives, as long as ___.", "ยินดีพิจารณาทางเลือกอื่น ตราบใดที่ ___", 4),
        ("Let's put this in writing so everyone's on the same page.", "เขียนเป็นลายลักษณ์อักษรไว้ ทุกคนจะได้เข้าใจตรงกัน", 4),
    ],
    "C3 หน้างาน / Commissioning": [
        ("Has this breaker been tested yet?", "เบรกเกอร์ตัวนี้เทสแล้วหรือยัง", 2),
        ("Please make sure it's isolated before you start.", "ตัดไฟให้แน่ใจก่อนเริ่มนะครับ", 2),
        ("The reading is higher than expected.", "ค่าที่วัดได้สูงกว่าที่คาด", 2),
        ("We need to redo this test.", "ต้องเทสใหม่", 2),
        ("Can you send me photos of the nameplate?", "ส่งรูป nameplate มาให้หน่อยได้ไหม", 2),
        ("This doesn't match the approved drawing.", "อันนี้ไม่ตรงกับแบบที่อนุมัติ", 3),
    ],
    "D1 ซื้อเวลาคิด": [
        ("Let me think about that for a second.", "ขอคิดแป๊บนึง", 1),
        ("That's a good question.", "คำถามดีครับ", 1),
        ("How can I put this?", "จะพูดยังไงดี", 2),
        ("I haven't thought about it that way before.", "ไม่เคยมองมุมนี้มาก่อนเลย", 3),
    ],
    "D2 เชื่อมความคิด": [
        ("First of all, ___.", "อย่างแรก ___", 1),
        ("On top of that, ___.", "นอกจากนั้น ___", 2),
        ("On the other hand, ___.", "ในทางกลับกัน ___", 2),
        ("That's why ___.", "นั่นเป็นเหตุผลที่ ___", 2),
        ("What I mean is, ___.", "ที่ผมหมายถึงคือ ___", 2),
    ],
    "D3 แก้ตัวเอง / นึกคำไม่ออก": [
        ("Sorry, let me rephrase that.", "ขอโทษ ขอพูดใหม่", 2),
        ("I can't think of the word, but it's the thing that ___.", "นึกคำไม่ออก แต่มันคือของที่ ___", 2),
        ("What's the word for ___?", "___ เรียกว่าอะไรนะ", 1),
    ],
    "E แสดงความเห็นแบบยาว": [
        ("From my perspective, ___.", "จากมุมมองของผม ___", 3),
        ("It really depends on ___.", "ขึ้นอยู่กับ ___ จริง ๆ", 2),
        ("There are pros and cons to this.", "มีทั้งข้อดีข้อเสีย", 2),
        ("I used to think ___, but now ___.", "เมื่อก่อนคิดว่า ___ แต่ตอนนี้ ___", 3),
        ("One thing worth mentioning is ___.", "อีกเรื่องที่ควรพูดถึงคือ ___", 4),
    ],
}

# ไอเดียเนื้อหาสำหรับเติมช่อง ___ (Substitution drill) — เพิ่มเรื่องงานของตัวเองได้เลย
SLOT_IDEAS = [
    "the cable schedule", "the transformer delivery", "the UPS commissioning test",
    "the busway IP rating", "the generator load test", "the chiller redundancy",
    "the short-circuit study", "the motor control center layout", "next Friday",
    "the client's design review", "the earthing system", "the harmonic filter",
    "the switchgear shop drawings", "the site inspection", "the power quality report",
]

# ---------------------------------------------------------------------
# Scenario bank สำหรับ Role-play — แก้/เพิ่มได้เลย
# ---------------------------------------------------------------------
SCENARIOS = [
    # (id, หมวด, ชื่อ, บทบาทของ AI, เป้าหมายของผู้ใช้, เลเวลขั้นต่ำ, วลีเป้าหมาย id)
    ("rest_wrong", "ชีวิตประจำวัน", "อาหารที่ได้ไม่ตรงกับที่สั่ง", "a waiter in a busy restaurant",
     "tell the waiter politely that your order is wrong and get it fixed", 1, ["p007", "p010", "p009"]),
    ("hotel_ac", "ชีวิตประจำวัน", "เช็คอินโรงแรมแล้วแอร์เสีย", "a hotel front desk receptionist",
     "check in, report that the air conditioning doesn't work, and ask for a late check-out", 1,
     ["p016", "p017", "p018"]),
    ("airport_way", "ชีวิตประจำวัน", "ถามทางที่สนามบิน", "an airport information desk staff member",
     "find out how to get to the train to the city centre and whether you can walk there", 1,
     ["p013", "p014", "p015"]),
    ("coworker_chat", "ชีวิตประจำวัน", "คุยเล่นกับเพื่อนร่วมงานต่างชาติ", "a friendly foreign colleague at the coffee machine",
     "make small talk about the week and the weekend, then end the conversation politely", 1,
     ["p001", "p003", "p005"]),
    ("doctor_appt", "ชีวิตประจำวัน", "โทรนัด / เลื่อนนัดหมอ", "a clinic receptionist on the phone",
     "make an appointment, then reschedule it to a different day", 1, ["p019", "p020", "p021"]),
    ("first_meeting", "งานทั่วไป", "แนะนำตัวในประชุมแรกของโปรเจกต์", "the project manager chairing a kick-off meeting",
     "introduce yourself and your role, and confirm the purpose and agenda of the meeting", 2,
     ["p024", "p025", "p026"]),
    ("weekly_update", "งานทั่วไป", "รายงานความคืบหน้าประจำสัปดาห์", "your line manager in a weekly 1-to-1",
     "give a status update, admit one item is behind schedule, and say what you are waiting for", 2,
     ["p049", "p050", "p053", "p054"]),
    ("extend_deadline", "งานทั่วไป", "ขอขยาย deadline", "a demanding client project manager",
     "explain a problem that delays your drawings and get a new deadline agreed", 2,
     ["p055", "p056", "p057", "p046"]),
    ("follow_up_call", "งานทั่วไป", "โทรติดตามเอกสารจาก supplier", "a supplier's sales engineer on the phone",
     "follow up on test reports that are late and get a firm date", 2, ["p051", "p052", "p059"]),
    ("chiller_redundancy", "งานวิศวกรรม", "อธิบาย redundancy ของ chiller ให้ลูกค้า", "a data center client who is not an engineer",
     "explain N+1 chiller redundancy in simple words and answer the client's questions", 3,
     ["p062", "p063", "p066", "p065"]),
    ("busway_ip", "งานวิศวกรรม", "ไม่ยอมรับ deviation เรื่อง IP rating ของ busway", "a contractor proposing a cheaper busway with a lower IP rating",
     "reject the deviation politely but firmly, ask for justification and test reports", 3,
     ["p069", "p070", "p071", "p072", "p073"]),
    ("sld_review", "งานวิศวกรรม", "เดิน design review ตาม single line diagram", "a senior reviewer from the client's engineering team",
     "walk the reviewer through the single line diagram and answer their technical questions", 3,
     ["p061", "p067", "p068", "p064"]),
    ("cx_agent", "งานวิศวกรรม", "ตอบคำถาม commissioning agent", "a strict commissioning agent during site testing",
     "answer questions about breaker testing, a high reading, and agree to redo a test", 3,
     ["p076", "p078", "p079", "p080"]),
    ("site_issue", "งานวิศวกรรม", "แจ้งปัญหาหน้างานกับผู้รับเหมา", "an electrical contractor's site supervisor",
     "point out that the installation does not match the approved drawing and agree on a fix", 3,
     ["p081", "p077", "p075"]),
    ("exec_explain", "งานวิศวกรรม", "อธิบายเรื่องเทคนิคให้ผู้บริหาร", "a CFO with no engineering background who cares about cost and risk",
     "explain why a 2N UPS design is worth the extra cost, in plain language", 4,
     ["p063", "p065", "p096", "p098"]),
    ("negotiate_scope", "งานวิศวกรรม", "ต่อรองขอบเขตงานกับลูกค้า", "a client who wants extra scope without extra cost or time",
     "negotiate: stay open to alternatives but protect cost and schedule", 4,
     ["p073", "p074", "p075", "p033"]),
]

# ---------------------------------------------------------------------
# Minimal pairs สำหรับคนไทย — (คำ A, คำ B)
# ---------------------------------------------------------------------
MINIMAL_PAIRS = {
    "r / l": [("right", "light"), ("rice", "lice"), ("road", "load"), ("pray", "play"), ("correct", "collect")],
    "v / w": [("vest", "west"), ("vine", "wine"), ("very", "wary"), ("vet", "wet"), ("veil", "whale")],
    "th / t / s": [("three", "tree"), ("think", "sink"), ("thank", "tank"), ("path", "pass"), ("both", "boat")],
    "final consonants": [("cap", "cab"), ("back", "bag"), ("rice", "rise"), ("height", "hide"), ("bet", "bed")],
    "-ed endings": [("play", "played"), ("check", "checked"), ("install", "installed"), ("test", "tested")],
    "-s endings": [("motor", "motors"), ("cable", "cables"), ("switch", "switches"), ("month", "months")],
    "sh / ch": [("ship", "chip"), ("share", "chair"), ("wash", "watch"), ("shoes", "choose")],
    "short / long vowel": [("ship", "sheep"), ("full", "fool"), ("live", "leave"), ("bit", "beat")],
}

FOUR32_TOPICS = [
    "What you worked on this week",
    "A system you are designing right now (explain it to a colleague)",
    "A problem you recently solved at work",
    "Your plans for the next holiday",
    "Why reliability matters in a data center",
    "How you got into electrical engineering",
]

# Time Capsule — ตอบคำถามชุดเดิมเดือนละครั้ง แล้วฟังเทียบกับเดือนแรก
TIME_CAPSULE_QUESTIONS = [
    "Introduce yourself: who you are, where you work and what you enjoy outside work.",
    "Explain your job and one project you are working on to someone who is not an engineer.",
    "Tell me about something interesting that happened to you recently.",
]

# แผนฝึกประจำวัน (นาที) ตามเลเวล: [(ชื่อ, แท็บ, L1-2, L3, L4-5)]
DAILY_PLAN = [
    ("🔊 เสียง (minimal pairs / read-aloud)", "Pronunciation", 5, 3, 2),
    ("📚 Phrase trainer (ใหม่ + ทบทวน)", "Phrases", 10, 7, 5),
    ("🎧 Shadowing (วลีจากคลัง)", "Shadowing & 4/3/2", 5, 5, 3),
    ("⏱️ 4/3/2 หรือ Free talk", "Shadowing & 4/3/2 / Free talk", 3, 5, 5),
    ("🎭 Role-play + Re-do", "Role-play", 5, 8, 12),
]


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
CREATE TABLE IF NOT EXISTS phrases(
    id TEXT PRIMARY KEY, category TEXT, situation TEXT, en TEXT, th_cue TEXT, level INTEGER,
    register TEXT, notes_th TEXT, source TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS phrase_reviews(
    id INTEGER PRIMARY KEY AUTOINCREMENT, phrase_id TEXT, created_at TEXT, mode TEXT,
    transcript TEXT, judged_ok INTEGER, naturalness INTEGER, azure_accuracy REAL, self_grade TEXT);
CREATE TABLE IF NOT EXISTS phrase_srs(
    phrase_id TEXT PRIMARY KEY, ease REAL, interval_days REAL, due_date TEXT, reps INTEGER,
    lapses INTEGER, first_seen TEXT);
CREATE TABLE IF NOT EXISTS roleplays(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, scenario_id TEXT, level INTEGER,
    n_turns INTEGER, transcript_json TEXT, feedback_json TEXT, parent_id INTEGER);
CREATE TABLE IF NOT EXISTS error_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source TEXT, error_type TEXT,
    said TEXT, better TEXT, explanation TEXT, drilled INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS level_history(created_at TEXT, level INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS time_capsule(
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, question_idx INTEGER, session_id INTEGER);
"""

_DB_READY = False


def db_connect():
    global _DB_READY
    conn = sqlite3.connect(DB_PATH)
    if not _DB_READY:
        conn.executescript(SCHEMA_SQL)
        seed_phrases(conn)
        _DB_READY = True
    return conn


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def today_iso():
    return dt.date.today().isoformat()


def seed_phrases(conn):
    """ใส่คลังวลีเริ่มต้นลง DB (ใส่ซ้ำไม่ได้ — วลีที่มีแล้วจะไม่ถูกแก้)"""
    n = 0
    for cat, items in SEED_PHRASES.items():
        for en, th, lvl in items:
            n += 1
            conn.execute("INSERT OR IGNORE INTO phrases VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (f"p{n:03d}", cat, cat, en, th, lvl, "neutral", "", "seed", now_iso()))
    conn.commit()


def setting_get(key, default=None):
    with db_connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def setting_set(key, value):
    with db_connect() as conn:
        conn.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value)))


def current_level():
    return int(setting_get("level", START_LEVEL))


def set_level(level, reason):
    setting_set("level", int(level))
    with db_connect() as conn:
        conn.execute("INSERT INTO level_history VALUES (?,?,?)", (now_iso(), int(level), reason))


def db_log_errors(source, errors):
    """errors = [{"error_type", "said", "better", "explanation"}]"""
    rows = [(now_iso(), source, (e.get("error_type") or "other").lower(), e.get("said", ""),
             e.get("better", ""), e.get("explanation") or e.get("why") or e.get("why_th") or "")
            for e in errors if e.get("said") or e.get("better")]
    if rows:
        with db_connect() as conn:
            conn.executemany("INSERT INTO error_log(created_at, source, error_type, said, better, "
                             "explanation) VALUES (?,?,?,?,?,?)", rows)


def phrase_add(en, th_cue, category, level, source, register="neutral", notes_th=""):
    pid = f"{source[:2]}_{hashlib.md5((en + now_iso()).encode()).hexdigest()[:8]}"
    with db_connect() as conn:
        conn.execute("INSERT INTO phrases VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (pid, category, category, en, th_cue, int(level), register, notes_th, source, now_iso()))
    return pid


def phrases_df():
    with db_connect() as conn:
        return pd.read_sql_query(
            """SELECT p.*, s.ease, s.interval_days, s.due_date, s.reps, s.lapses, s.first_seen
               FROM phrases p LEFT JOIN phrase_srs s ON s.phrase_id = p.id""", conn)


# --- Spaced repetition (SM-2 แบบง่าย) ---
SELF_GRADES = {"Again": 0, "Hard": 3, "Good": 4, "Easy": 5}


def srs_update(phrase_id, grade):
    q = SELF_GRADES[grade]
    with db_connect() as conn:
        row = conn.execute("SELECT ease, interval_days, reps, lapses, first_seen FROM phrase_srs "
                           "WHERE phrase_id=?", (phrase_id,)).fetchone()
        ease, interval, reps, lapses, first = row if row else (2.5, 0.0, 0, 0, today_iso())
        if q < 3:
            reps, interval, lapses = 0, 0, lapses + 1     # วันนี้ทวนอีกรอบ แล้วพรุ่งนี้มาใหม่
            ease = max(1.3, ease - 0.2)
        else:
            reps += 1
            if reps == 1:
                interval = 1
            elif reps == 2:
                interval = 3
            else:
                interval = interval * ease
            if q == 3:
                interval, ease = max(1, interval * 0.6), max(1.3, ease - 0.15)
            elif q == 5:
                interval, ease = interval * 1.3, ease + 0.15
        due = (dt.date.today() + dt.timedelta(days=max(int(round(interval)), 1 if q >= 3 else 0)))
        conn.execute("INSERT OR REPLACE INTO phrase_srs VALUES (?,?,?,?,?,?,?)",
                     (phrase_id, ease, interval, due.isoformat(), reps, lapses, first))
    return due


def db_save_phrase_review(phrase_id, mode, transcript, judged_ok, naturalness, azure_acc, grade):
    with db_connect() as conn:
        conn.execute("INSERT INTO phrase_reviews(phrase_id, created_at, mode, transcript, judged_ok, "
                     "naturalness, azure_accuracy, self_grade) VALUES (?,?,?,?,?,?,?,?)",
                     (phrase_id, now_iso(), mode, transcript, judged_ok, naturalness, azure_acc, grade))


def build_phrase_queue(level, n_new=NEW_PHRASES_PER_DAY):
    """คิววันนี้ = วลีครบกำหนดทบทวน + วลีใหม่ (70% ตรงเลเวล / 20% สูงกว่า / 10% จาก error log & ของฉัน)"""
    df = phrases_df()
    today = today_iso()
    due = df[df["due_date"].notna() & (df["due_date"] <= today)].sort_values("due_date")
    introduced_today = int((df["first_seen"] == today).sum())
    n_new = max(n_new - introduced_today, 0)

    new = df[df["due_date"].isna()]
    pools = {
        "at_level": new[(new["level"] <= level) & (new["source"] == "seed")],
        "above": new[(new["level"] == level + 1) & (new["source"] == "seed")],
        "error_log": new[new["source"] != "seed"],
    }
    picked = []
    for name, share in PHRASE_MIX.items():
        pool = pools[name].sort_values("level")
        k = min(len(pool), round(n_new * share))
        picked += list(pool.head(k * 2).sample(k, random_state=None)["id"]) if k else []
    # เติมให้ครบถ้าบางกลุ่มหมด
    rest = new[~new["id"].isin(picked) & (new["level"] <= level + 1)].sort_values("level")
    picked += list(rest.head(max(n_new - len(picked), 0))["id"])
    return list(due["id"]) + picked[:n_new]


def phrase_by_id(pid):
    with db_connect() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM phrases WHERE id=?", (pid,)).fetchone()
    return dict(row) if row else None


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
    to_wav16k(src, dst)
    src.unlink(missing_ok=True)
    return dst


def to_wav16k(src, dst):
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(dst)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg แปลงไฟล์ไม่สำเร็จ: {proc.stderr.strip()}")
    return dst


def tts_to_file(text, rate="+0%", voice=None):
    """สร้างเสียงตัวอย่างด้วย edge-tts (ฟรี, เก็บ cache ไว้ ไม่ต้องสร้างซ้ำ)"""
    voice = voice or TTS_VOICE
    path = TTS_DIR / (hashlib.md5(f"{voice}|{rate}|{text}".encode()).hexdigest() + ".mp3")
    if not path.exists():
        import edge_tts
        asyncio.run(edge_tts.Communicate(text, voice, rate=rate).save(str(path)))
    return path


def level_rate():
    return TTS_RATE_BY_LEVEL.get(current_level(), "+0%")


def play_tts(text, key, rate=None, voice=None, autoplay=False, container=st):
    """แสดงเครื่องเล่นเสียง TTS (ถ้าสร้างไม่ได้ เช่น ไม่มีเน็ต จะแจ้งเตือนแทน)"""
    try:
        container.audio(str(tts_to_file(text, rate or level_rate(), voice)), autoplay=autoplay)
    except Exception as e:
        container.warning(f"สร้างเสียงไม่ได้ (edge-tts ต้องใช้อินเทอร์เน็ต): {e}")


# --- Pitch (intonation) — ใช้ numpy ล้วน ไม่ต้องลง librosa ---
def read_wav16k(path):
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data, sr


def pitch_contour(path, fmin=75, fmax=400, frame=0.04, hop=0.01):
    """คืน list ของ f0 (Hz) ต่อเฟรม 10ms — ช่วงไม่มีเสียงพูด = NaN (autocorrelation แบบง่าย)"""
    import numpy as np
    x, sr = read_wav16k(path)
    n, h = int(frame * sr), int(hop * sr)
    if len(x) < n:
        return np.array([])
    rms_all = np.sqrt(np.mean(x ** 2)) + 1e-9
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    f0 = []
    for start in range(0, len(x) - n, h):
        fr = x[start:start + n] - x[start:start + n].mean()
        if np.sqrt(np.mean(fr ** 2)) < rms_all * 0.5:
            f0.append(np.nan)
            continue
        ac = np.correlate(fr, fr, mode="full")[n - 1:]
        if ac[0] <= 0:
            f0.append(np.nan)
            continue
        seg = ac[lag_min:lag_max]
        lag = int(np.argmax(seg)) + lag_min
        f0.append(sr / lag if ac[lag] / ac[0] > 0.35 else np.nan)
    return np.array(f0)


def contour_semitones(f0, points=120):
    """ตัดช่วงเงียบหัวท้าย → แปลงเป็น semitone เทียบค่ากลางของผู้พูด → ย่อ/ขยายเวลาให้เท่ากัน"""
    import numpy as np
    voiced = np.where(~np.isnan(f0))[0]
    if len(voiced) < 5:
        return None
    f0 = f0[voiced[0]:voiced[-1] + 1]
    st_ = 12 * np.log2(f0 / np.nanmedian(f0))
    st_[np.abs(st_) > 12] = np.nan                       # ตัด octave error
    idx = np.linspace(0, len(st_) - 1, points)
    return np.array([st_[int(round(i))] for i in idx])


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


@st.cache_data(ttl=30, show_spinner=False)
def ollama_alive():
    import urllib.request
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1.5) as r:
            models = [m["name"] for m in json.loads(r.read()).get("models", [])]
        return True, models
    except Exception:
        return False, []


def claude_credentials():
    """มี key ใน env หรือเคย `ant auth login` ไว้"""
    return bool(ANTHROPIC_API_KEY or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_PROFILE")
                or (Path.home() / ".config" / "anthropic").exists())


def llm_provider():
    if LLM_PROVIDER in ("claude", "ollama", "none"):
        return LLM_PROVIDER
    if claude_credentials():
        return "claude"
    return "ollama" if ollama_alive()[0] else "none"


def llm_ready():
    p = llm_provider()
    if p == "claude":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "ยังไม่ได้ติดตั้งแพ็กเกจ anthropic"
        return True, "Claude"
    if p == "ollama":
        alive, models = ollama_alive()
        if not alive:
            return False, f"ต่อ Ollama ที่ {OLLAMA_URL} ไม่ได้ (เปิดโปรแกรม Ollama ก่อน)"
        if not any(m.split(":")[0] == OLLAMA_MODEL.split(":")[0] for m in models):
            return False, f"Ollama ยังไม่มีโมเดล {OLLAMA_MODEL} — รัน: ollama pull {OLLAMA_MODEL}"
        return True, f"Ollama ({OLLAMA_MODEL})"
    return False, ("ยังไม่ได้ตั้งค่า AI: ใส่ ANTHROPIC_API_KEY หรือติดตั้ง Ollama (ฟรี) — "
                   "ส่วนที่ไม่ใช้ AI ยังใช้ได้ครบ")


def _ollama_chat(system, messages, schema=None):
    import urllib.request
    body = {"model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0.4},
            "messages": ([{"role": "system", "content": system}] if system else []) + messages}
    if schema:
        body["format"] = schema
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"]


def _claude_call(system, messages, tier, schema=None, max_tokens=16000):
    """เรียก Claude 1 ครั้ง → (ข้อความ, error)"""
    import anthropic
    model, effort = ((CLAUDE_MODEL_FAST, CLAUDE_EFFORT_FAST) if tier == "fast"
                     else (CLAUDE_MODEL, CLAUDE_EFFORT))
    output_config = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    kwargs = dict(model=model, max_tokens=max_tokens, output_config=output_config, messages=messages)
    if system:
        kwargs["system"] = system
    client = anthropic.Anthropic()          # อ่าน ANTHROPIC_API_KEY หรือโปรไฟล์จาก `ant auth login`
    for _attempt in range(2):
        try:
            resp = client.messages.create(**kwargs)
        except anthropic.AuthenticationError:
            return None, "API key ของ Claude ไม่ถูกต้อง"
        except anthropic.APIConnectionError:
            return None, "เชื่อมต่อ Claude API ไม่ได้ (เช็กอินเทอร์เน็ต)"
        except anthropic.RateLimitError:
            return None, "เรียก Claude API ถี่เกินไป รอสักครู่แล้วลองใหม่"
        except anthropic.APIStatusError as e:
            return None, f"Claude API error {e.status_code}: {e.message}"
        if resp.stop_reason == "schema_enforcement_failed":
            continue                         # ส่งซ้ำได้ ลองอีกครั้ง
        if resp.stop_reason == "refusal":
            return None, "Claude ปฏิเสธคำขอนี้ ลองใหม่อีกครั้ง"
        if resp.stop_reason == "max_tokens":
            return None, "คำตอบยาวเกิน max_tokens"
        return next((b.text for b in resp.content if b.type == "text"), ""), None
    return None, "AI ตอบไม่ตรงรูปแบบ JSON ลองใหม่อีกครั้ง"


def llm_json(prompt, schema, tier="fast", system=None):
    """ถาม AI แล้วได้ dict ตาม schema กลับมา — ถ้าพลาดจะได้ {"error": "..."}"""
    ok, why = llm_ready()
    if not ok:
        return {"error": why}
    messages = [{"role": "user", "content": prompt}]
    try:
        if llm_provider() == "ollama":
            text, err = _ollama_chat(system, messages, schema), None
        else:
            text, err = _claude_call(system, messages, tier, schema)
    except Exception as e:
        return {"error": f"เรียก AI ไม่สำเร็จ: {e}"}
    if err:
        return {"error": err}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"error": "อ่าน JSON จาก AI ไม่ได้", "raw": text}


def llm_chat(system, messages, tier="fast"):
    """บทสนทนาธรรมดา (role-play) → (ข้อความ, error)"""
    ok, why = llm_ready()
    if not ok:
        return None, why
    try:
        if llm_provider() == "ollama":
            return _ollama_chat(system, messages), None
        return _claude_call(system, messages, tier, max_tokens=4000)
    except Exception as e:
        return None, f"เรียก AI ไม่สำเร็จ: {e}"


def lang_rule():
    return ("Write all explanations in Thai. Keep every English example, correction and model "
            "sentence in English." if FEEDBACK_LANGUAGE == "th" else "Write everything in English.")


def get_ai_feedback(part, question, transcript, m, az):
    """ส่ง transcript + metrics + คะแนน Azure ให้ AI examiner → ได้ JSON feedback"""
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

    prompt = EXAMINER_PROMPT.format(
        target=TARGET_BAND, part=part, question=question, transcript=transcript,
        wpm=m["wpm"], pause_th=PAUSE_THRESHOLD_SEC, n_pauses=m["n_pauses"],
        longest=m["longest_pause"], mlr=m["mlr"], fpm=m["fillers_per_min"],
        low_conf=", ".join(m["low_conf_words"]) or "none", azure=azure_txt, lang_rule=lang_rule())
    return llm_json(prompt, FEEDBACK_SCHEMA, tier="main")


# ---------------------------------------------------------------------
# Prompts + schemas ของ Phrase trainer / Role-play / Error drill
# ---------------------------------------------------------------------
def _obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props),
            "additionalProperties": False}


_S, _I, _B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
ERROR_TYPES = ["article", "ed_ending", "s_ending", "sva", "word_form", "tense", "preposition",
               "collocation", "word_order", "missing_word", "unnatural", "other", "none"]
_ERR = {"type": "string", "enum": ERROR_TYPES}

RECALL_SCHEMA = _obj({"meaning_ok": _B, "naturalness": _I, "user_version_ok": _B, "better": _S,
                      "tip_th": _S, "error_type": _ERR})

RECALL_PROMPT = """You are a friendly English speaking coach for a Thai electrical engineer.
The user saw a Thai cue and tried to SAY it in English (spoken, not written).

Thai cue: {th}
Situation / category: {cat}
Reference phrase: {en}
What the user said (speech recognition, may contain recognition errors): {said}

Judge generously about recognition errors (similar-sounding words), but strictly about grammar.
- meaning_ok: same meaning as the cue? ___ in the cue means the user may fill in any content.
- naturalness: 1-5 (5 = a native speaker would naturally say it this way in that situation)
- user_version_ok: true if the user's own wording is acceptable even if different from the reference
- better: the most natural version that keeps the user's content (do not force the reference wording)
- tip_th: ONE short tip in Thai
- error_type: the main error type, or "none"
"""

SUGGEST_SCHEMA = _obj({"options": {"type": "array", "items": _obj(
    {"register": {"type": "string", "enum": ["casual", "neutral", "formal"]}, "en": _S,
     "note_th": _S})}, "category": _S, "level": _I})

SUGGEST_PROMPT = """A Thai electrical engineer could not find the English words for this while
speaking. Thai: {th}
Context (optional): {ctx}

Give 3 natural SPOKEN English versions: casual, neutral, formal. Keep them short and reusable,
use ___ for the part that changes. note_th = when to use it (Thai, short). Also pick a short
category name (English or Thai) and a CEFR-like level 1-5 (1=A2 ... 5=C2)."""

ROLEPLAY_SYSTEM = """You are playing: {ai_role}.
Scenario: {title}. The user is a Thai electrical engineer practising spoken English, level {level}/5.
The user's goal: {goal}

Rules:
- Stay in character. Reply with 1-3 short sentences of natural SPOKEN English (no lists, no emojis,
  no stage directions, no markdown) — your reply will be read aloud by text-to-speech.
- {difficulty}
- Never correct the user's English during the conversation, just respond naturally.
- If the user's sentence is unclear (speech recognition errors), react like a real person would.
- After about {turns} exchanges, wrap up the scene naturally and end your final line with [END].
- Start the conversation yourself with a natural opening line."""

ROLEPLAY_DIFFICULTY = {
    1: "Use very simple words, speak slowly, and ask only one simple question at a time.",
    2: "Use simple everyday words and ask one question at a time.",
    3: "Speak at normal speed and ask natural follow-up questions.",
    4: "Speak naturally; sometimes interrupt, disagree, or ask an unexpected question.",
    5: "Be a tough, realistic counterpart: interrupt, push back, change topic suddenly, "
       "and ask probing questions the user did not prepare for.",
}

ROLEPLAY_FB_SCHEMA = _obj({
    "rewrite": {"type": "array", "items": _obj({"said": _S, "better": _S, "why_th": _S})},
    "target_phrases_used": {"type": "array", "items": _S},
    "target_phrases_missed": {"type": "array", "items": _S},
    "hesitation_points": {"type": "array", "items": _S},
    "errors": {"type": "array", "items": _obj({"error_type": _ERR, "said": _S, "better": _S})},
    "went_well_th": _S, "pronunciation_th": _S, "redo_focus_th": _S,
    "new_phrases": {"type": "array", "items": _obj({"en": _S, "th_cue": _S, "situation": _S})},
})

ROLEPLAY_FB_PROMPT = """Review this spoken role-play (user lines come from speech recognition and
may contain recognition errors — do not punish those).
Scenario: {title}. User goal: {goal}. User level: {level}/5.
Target phrases: {targets}
Fluency metrics per user turn: {metrics}

Transcript:
{transcript}

Return:
- rewrite: max 5 user sentences worth rewriting, highest impact first (said -> better, why in Thai)
- target_phrases_used / target_phrases_missed (from the target list, judge by meaning)
- hesitation_points: where the user was slow, stuck or vague
- errors: grammar/usage errors with error_type
- went_well_th: one genuine strength
- pronunciation_th: likely pronunciation issues (from words the recognizer misheard), or "-"
- redo_focus_th: the ONE thing to fix when redoing the same scenario
- new_phrases: 1-3 reusable phrases the user needed (Thai cue in Thai)
{lang_rule}"""

DRILL_SCHEMA = _obj({"items": {"type": "array", "items": _obj({"en": _S, "th_cue": _S})},
                     "explain_th": _S})

DRILL_PROMPT = """A Thai electrical engineer keeps making this English error type: {etype}.
Examples of their mistakes (said -> better):
{examples}

Create 5 short SPOKEN practice sentences that force correct use of this point, mixing daily life
and engineering work. For each, give the English sentence and a natural Thai cue (th_cue) the user
will translate aloud. explain_th = a short rule explanation in Thai."""


# =====================================================================
# 8) PIPELINE — รวมทุกขั้นตอนในฟังก์ชันเดียว
# =====================================================================
def analyze_recording(audio_bytes, filename, mode, part="", question="",
                      reference_text=None, use_ai=False, parent_id=None, use_azure=True):
    """อัด/อัปโหลด → WAV → Whisper → metrics → Azure → (AI) → บันทึก DB
    คืนค่า dict ที่เอาไปแสดงผลได้เลย"""
    wav = save_audio_as_wav(audio_bytes, filename, mode)
    transcript, words, duration = transcribe(wav)
    m = compute_metrics(words, duration)
    session_id = db_save_session(mode, part, question, wav, transcript, m,
                                 is_redo=parent_id is not None, parent_id=parent_id)

    az = (assess_pronunciation(wav, reference_text, duration) if use_azure
          else {"ok": False, "reason": "ปิด Azure ในโหมดนี้เพื่อประหยัดโควตา — ใช้ Whisper แทน"})
    if az["ok"]:
        db_save_azure(session_id, az)

    fb = None
    if use_ai:
        fb = get_ai_feedback(part or mode, question or "(free talk)", transcript, m, az)
        if "error" not in fb:
            db_save_feedback(session_id, fb)
            db_log_errors(mode, [dict(e, error_type="grammar") for e in fb["grammar_errors"]])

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
        col1.dataframe(df, hide_index=True, width="stretch")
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
            hide_index=True, width="stretch")
    if fb["vocab_upgrades"]:
        st.markdown("**อัปเกรดคำศัพท์**")
        st.dataframe(pd.DataFrame(fb["vocab_upgrades"]).rename(
            columns={"said": "ที่พูด", "upgrade": "ใช้แทน", "example": "ตัวอย่าง"}),
            hide_index=True, width="stretch")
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


def audio_picker(key, allow_upload=True):
    """อัดเสียงจากไมค์ หรืออัปโหลดไฟล์ → คืน (bytes, ชื่อไฟล์) หรือ None"""
    rec = st.audio_input("🎙️ กดเพื่ออัดเสียง", key=f"rec_{key}")
    up = (st.file_uploader("หรืออัปโหลดไฟล์เสียง", type=["wav", "m4a", "mp3", "ogg", "webm"],
                           key=f"up_{key}") if allow_upload else None)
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
        st.dataframe(compare_table(first, redo), width="stretch")
        show_fluency(redo)
        show_pronunciation(redo, f"{state_key}_redo")
        show_feedback(redo["feedback"])


# ---------------------------- แท็บต่าง ๆ ----------------------------
def tab_free_talk():
    st.markdown("พูดเรื่องอะไรก็ได้ 1–2 นาที แล้วดูว่าพูดคล่องแค่ไหน")
    topic = st.text_input("หัวข้อที่จะพูด (ไม่บังคับ)", placeholder="เช่น My job as an electrical engineer")
    use_ai = st.checkbox("ขอ feedback จาก AI examiner ด้วย", value=llm_ready()[0], key="free_ai")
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

    use_ai = st.checkbox("ขอ feedback จาก AI examiner", value=llm_ready()[0], key="ielts_ai")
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


# ---------------------------- Level engine ----------------------------
LEVEL_INFO = {
    1: ("Foundation (≈A2)", "ทักทาย สั่งของ ขอความช่วยเหลือ ตอบคำถามสั้น ๆ"),
    2: ("Survival (≈B1)", "small talk ได้, รายงานสถานะงานสั้น ๆ, โทรนัด/ติดตามงาน"),
    3: ("Fluent (≈B2)", "ร่วมประชุม แสดงความเห็น อธิบายระบบได้ 2 นาที"),
    4: ("Professional (≈C1)", "แย้ง/ต่อรองในประชุม, ตอบคำถามที่ไม่ได้เตรียม, present"),
    5: ("Expert (≈C2)", "ปรับระดับภาษาตามคนฟัง, อธิบายเรื่องซับซ้อนให้คนนอกเข้าใจ"),
}
FLUENCY_MODES = ("free_talk", "ielts", "432", "roleplay", "time_capsule")
KPI_LABEL = {"wpm": ("WPM", ">="), "mlr": ("MLR", ">="), "max_pause": ("หยุดนานสุด (วิ)", "<="),
             "fillers_per_min": ("Filler/นาที", "<="), "azure_accuracy": ("Azure accuracy", ">="),
             "azure_prosody": ("Azure prosody", ">="), "recall_rate": ("ดึงวลีได้ (Recall)", ">=")}


def recall_rate(n=30):
    with db_connect() as conn:
        rows = conn.execute("SELECT judged_ok FROM phrase_reviews WHERE mode='recall' "
                            "ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return sum(r[0] or 0 for r in rows) / len(rows) if rows else None


def kpi_status(level):
    """ดู PROMOTE_WINDOW session ล่าสุด ว่าผ่าน KPI ของเลเวลนี้กี่ครั้ง"""
    kpi = LEVEL_KPI.get(level, {})
    fluency_keys = {"wpm", "mlr", "max_pause", "fillers_per_min"}
    where = (f"s.mode IN ({','.join('?' * len(FLUENCY_MODES))}) AND s.duration_sec >= 15"
             if fluency_keys & set(kpi) else "p.accuracy IS NOT NULL")
    params = FLUENCY_MODES if fluency_keys & set(kpi) else ()
    with db_connect() as conn:
        df = pd.read_sql_query(
            f"""SELECT s.created_at, s.mode, s.wpm, s.mlr, s.longest_pause, s.fillers_per_min,
                       p.accuracy, p.prosody
                FROM sessions s LEFT JOIN pron_scores p ON p.session_id = s.id
                WHERE {where} ORDER BY s.id DESC LIMIT ?""", conn, params=(*params, PROMOTE_WINDOW))
    rr = recall_rate()
    col = {"wpm": "wpm", "mlr": "mlr", "max_pause": "longest_pause", "fillers_per_min": "fillers_per_min",
           "azure_accuracy": "accuracy", "azure_prosody": "prosody"}
    passes = []
    for _, row in df.iterrows():
        checks = []
        for k, target in kpi.items():
            if k == "recall_rate":
                if rr is not None:
                    checks.append(rr >= target)
                continue
            v = row[col[k]]
            if pd.isna(v):
                continue                    # ไม่มีข้อมูล (เช่น ไม่ได้ใช้ Azure) → ข้ามเกณฑ์นี้
            checks.append(v >= target if KPI_LABEL[k][1] == ">=" else v <= target)
        passes.append(bool(checks) and all(checks))
    df["ผ่าน"] = ["✅" if p else "❌" for p in passes]
    return dict(n=len(df), n_pass=sum(passes), df=df, recall_rate=rr, kpi=kpi)


def show_level_check(level):
    ks = kpi_status(level)
    kpi_txt = " · ".join(f"{KPI_LABEL[k][0]} {KPI_LABEL[k][1]} {v}" for k, v in ks["kpi"].items())
    st.markdown(f"**เกณฑ์เลื่อนขั้นจาก L{level}:** {kpi_txt}  \n"
                f"ผ่าน **{ks['n_pass']} / {ks['n']}** session ล่าสุด (ต้องผ่าน {PROMOTE_REQUIRED} จาก {PROMOTE_WINDOW})")
    if ks["recall_rate"] is not None:
        st.caption(f"อัตราดึงวลีได้ (Recall 30 ครั้งล่าสุด): {ks['recall_rate']:.0%}")
    if ks["n"]:
        with st.expander("ดูรายละเอียด session ที่ใช้วัด"):
            st.dataframe(ks["df"], hide_index=True, width="stretch")
    if level < 5 and ks["n_pass"] >= PROMOTE_REQUIRED:
        st.success(f"🎉 พร้อมเลื่อนเป็น L{level + 1} {LEVEL_INFO[level + 1][0]} แล้ว!")
        if st.button(f"⬆️ เลื่อนเป็น L{level + 1}", type="primary", key="promote"):
            set_level(level + 1, f"ผ่าน KPI {ks['n_pass']}/{ks['n']}")
            st.balloons()
            st.rerun()
    elif ks["n"] >= PROMOTE_WINDOW and ks["n_pass"] <= 1 and level > 1:
        st.warning("⚠️ ช่วงนี้ยังห่างเกณฑ์ค่อนข้างมาก — ลองลดเลเวลลงชั่วคราวที่แถบด้านซ้ายก็ได้ "
                   "(ระบบไม่ลดให้เอง)")


# ---------------------------- Pronunciation ----------------------------
def tab_pronunciation():
    mode = st.radio("โหมด", ["📖 Read-aloud", "👂 Minimal pairs: ฟังแยกเสียง",
                             "🗣️ Minimal pairs: พูดให้เครื่องฟังออก"], horizontal=True, key="pron_mode")
    if mode.startswith("📖"):
        read_aloud_section()
    elif "ฟัง" in mode:
        minimal_listen()
    else:
        minimal_speak()

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🎯 10 เสียงที่อ่อนที่สุด (Azure)")
        weak = weakest_phonemes()
        if weak.empty:
            st.caption("ยังไม่มีข้อมูล — ต้องใช้ Azure และฝึกสักพักก่อน")
        else:
            st.dataframe(weak, hide_index=True, width="stretch")
    with c2:
        st.subheader("📊 ความแม่นยำ Minimal pairs")
        stats = pair_stats()
        if stats.empty:
            st.caption("ยังไม่มีข้อมูล")
        else:
            st.dataframe(stats, hide_index=True, width="stretch")


def read_aloud_section():
    st.markdown("**Read-aloud:** อ่านประโยคเป้าหมาย → ได้คะแนนการออกเสียงรายคำ/ราย phoneme")
    ok, reason = azure_available()
    if not ok:
        st.info(reason)
    cat = st.selectbox("หมวดที่อยากฝึก", list(READ_ALOUD_SENTENCES))
    sentence = st.selectbox("ประโยค", READ_ALOUD_SENTENCES[cat])
    custom = st.text_input("หรือพิมพ์ประโยคเอง")
    target = custom.strip() or sentence
    st.markdown(f"### 📖 {target}")
    play_tts(target, "ra_tts")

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


def pair_stats():
    with db_connect() as conn:
        return pd.read_sql_query(
            """SELECT category AS หมวด, ROUND(AVG(correct) * 100) AS ถูก_เปอร์เซ็นต์, COUNT(*) AS ครั้ง
               FROM drill_results WHERE category LIKE 'listen:%' OR category LIKE 'speak:%'
               GROUP BY category ORDER BY ถูก_เปอร์เซ็นต์""", conn)


def pick_pair_category(kind):
    """หมวดที่ผิดบ่อย = ถูกสุ่มบ่อยขึ้น"""
    acc = {}
    for _, r in pair_stats().iterrows():
        k, cat = r["หมวด"].split(":", 1)
        if k == kind:
            acc[cat] = r["ถูก_เปอร์เซ็นต์"] / 100
    cats = list(MINIMAL_PAIRS)
    return random.choices(cats, [1.2 - acc.get(c, 0.5) for c in cats])[0]


def save_drill(category, target, heard, correct):
    with db_connect() as conn:
        conn.execute("INSERT INTO drill_results(created_at, category, target, heard, correct) "
                     "VALUES (?,?,?,?,?)", (now_iso(), category, target, heard, int(correct)))


def new_pair_item(state_key, kind, choice):
    cat = pick_pair_category(kind) if choice.startswith("🎯") else choice
    pair = random.choice(MINIMAL_PAIRS[cat])
    st.session_state[state_key] = dict(cat=cat, pair=pair, target=random.choice(pair), answer=None,
                                       n=st.session_state.get(state_key, {}).get("n", 0) + 1, res=None)


def minimal_listen():
    st.caption("ฟังเสียง แล้วเลือกว่าได้ยินคำไหน — ฝึกหูก่อน ปากจะตามมา (ฟรี ไม่ใช้ Azure)")
    choice = st.selectbox("หมวด", ["🎯 สุ่มเน้นจุดอ่อน"] + list(MINIMAL_PAIRS), key="ml_cat")
    s = st.session_state
    if "ml_item" not in s or st.button("➡️ ข้อต่อไป", key="ml_next"):
        new_pair_item("ml_item", "listen", choice)
    it = s["ml_item"]
    st.markdown(f"หมวด **{it['cat']}** — ได้ยินคำไหน?")
    play_tts(it["target"], f"ml_{it['n']}", rate="-10%")
    cols = st.columns(2)
    for col, w in zip(cols, it["pair"]):
        if col.button(w, key=f"ml_{it['n']}_{w}", width="stretch", disabled=it["answer"] is not None):
            it["answer"] = w
            save_drill(f"listen:{it['cat']}", it["target"], w, w == it["target"])
            st.rerun()
    if it["answer"]:
        if it["answer"] == it["target"]:
            st.success(f"✅ ถูกต้อง: **{it['target']}**")
        else:
            st.error(f"❌ เสียงนั้นคือ **{it['target']}** (คุณเลือก {it['answer']})")
        st.caption("ฟังเทียบทั้งสองคำ:")
        cols = st.columns(2)
        for col, w in zip(cols, it["pair"]):
            col.markdown(f"**{w}**")
            play_tts(w, f"ml_cmp_{w}", rate="-20%", container=col)


def minimal_speak():
    st.caption("พูดคำที่แสดง — ถ้าเครื่องได้ยินเป็นอีกคำ แปลว่าคนฟังก็อาจได้ยินผิดเหมือนกัน")
    choice = st.selectbox("หมวด", ["🎯 สุ่มเน้นจุดอ่อน"] + list(MINIMAL_PAIRS), key="ms_cat")
    s = st.session_state
    if "ms_item" not in s or st.button("➡️ คำต่อไป", key="ms_next"):
        new_pair_item("ms_item", "speak", choice)
    it = s["ms_item"]
    other = [w for w in it["pair"] if w != it["target"]][0]
    st.markdown(f"### 🗣️ พูดคำว่า **{it['target']}**  (ไม่ใช่ *{other}*)")
    play_tts(it["target"], f"ms_{it['n']}", rate="-10%")
    audio = audio_picker(f"ms_{it['n']}", allow_upload=False)
    if audio and it["res"] is None and st.button("ตรวจ", type="primary", key=f"ms_btn_{it['n']}"):
        res = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="minimal_pair",
                               part=it["cat"], question=it["target"], reference_text=it["target"])
        if res:
            heard = [normalize(w["word"]) for w in res["words"]]
            correct = it["target"].lower() in heard and other.lower() not in heard
            save_drill(f"speak:{it['cat']}", it["target"], res["transcript"], correct)
            it["res"], it["correct"] = res, correct
    if it["res"]:
        if it["correct"]:
            st.success(f"✅ เครื่องได้ยิน “{it['res']['transcript']}” — ชัดเจน!")
        else:
            st.error(f"❌ เครื่องได้ยิน “{it['res']['transcript']}” — ลองฟังตัวอย่างแล้วพูดใหม่ (กด ➡️ เพื่อไปต่อ)")
        if it["res"]["azure"]["ok"]:
            show_pronunciation(it["res"], f"ms_{it['n']}")


# ---------------------------- Phrase trainer ----------------------------
def coverage(ref, said):
    """สัดส่วนคำของวลีอ้างอิงที่พูดออกมาตามลำดับ (ไม่นับช่อง ___)"""
    r = [t for t in (normalize(x) for x in ref.replace("___", " ").split()) if t]
    h = [t for t in (normalize(x) for x in said.split()) if t]
    if not r:
        return 1.0
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(r)


def judge_recall(p, transcript):
    """มี AI → ให้ AI ตัดสินความหมาย + ความเป็นธรรมชาติ / ไม่มี → เทียบคำแบบตรงตัว (ฟรี)"""
    ai_err = None
    if llm_ready()[0] and transcript.strip():
        r = llm_json(RECALL_PROMPT.format(th=p["th_cue"], cat=p["category"], en=p["en"],
                                          said=transcript), RECALL_SCHEMA, tier="fast")
        if "error" not in r:
            r["engine"] = "ai"
            return r
        ai_err = r["error"]
    cov = coverage(p["en"], transcript)
    ok = cov >= RECALL_FUZZY_OK
    return {"meaning_ok": ok, "naturalness": None, "user_version_ok": ok, "better": p["en"],
            "tip_th": (f"ตรงกับวลีอ้างอิง {cov:.0%} — ตรวจแบบเทียบคำตรงตัว ถ้าคุณพูดความหมายเดียวกัน"
                       f"ด้วยคำอื่นที่ถูกต้อง กด 'ฉันพูดถูกแล้ว' ได้เลย"),
            "error_type": "none", "engine": "fuzzy", "coverage": cov, "ai_error": ai_err}


def suggest_grade(j):
    if not j["meaning_ok"]:
        return "Again"
    nat = j.get("naturalness")
    if nat is None:
        return "Good" if j.get("coverage", 1) >= 0.95 or j.get("override") else "Hard"
    return "Easy" if nat >= 5 else "Good" if nat >= 4 else "Hard"


def srs_known(pid):
    with db_connect() as conn:
        return conn.execute("SELECT 1 FROM phrase_srs WHERE phrase_id=?", (pid,)).fetchone() is not None


def fill_slots(en, slot):
    return en.replace("___", slot.strip() or "something")


def tab_phrases():
    sub = st.radio("เมนู", ["🧠 ฝึกวันนี้", "🔁 Substitution drill", "➕ เพิ่มวลีของฉัน", "📋 คลังวลี"],
                   horizontal=True, key="ph_sub", label_visibility="collapsed")
    if sub.startswith("🧠"):
        phrase_session()
    elif sub.startswith("🔁"):
        substitution_drill()
    elif sub.startswith("➕"):
        add_my_phrase()
    else:
        phrase_library()


def phrase_session():
    s = st.session_state
    lvl = current_level()
    top = st.columns([4, 1])
    if "ph_queue" not in s or top[1].button("🔄 สร้างคิวใหม่", key="ph_rebuild"):
        s.ph_queue, s.ph_pos, s.ph_res, s.ph_redo, s.ph_attempt = build_phrase_queue(lvl), 0, None, None, 0
    q = s.ph_queue
    if s.ph_pos >= len(q):
        st.success("🎉 ครบคิววันนี้แล้ว! วลีที่ทบทวนจะกลับมาตามกำหนด SRS")
        st.caption("อยากฝึกต่อ: ลอง Substitution drill หรือ Role-play เพื่อเอาวลีไปใช้จริง "
                   "(กด 'สร้างคิวใหม่' ถ้ายังไม่ครบโควตาวลีใหม่วันนี้)")
        return
    top[0].progress(s.ph_pos / len(q), text=f"วลีที่ {s.ph_pos + 1} / {len(q)}")
    p = phrase_by_id(q[s.ph_pos])
    if p is None:
        s.ph_pos += 1
        st.rerun()
    is_new = not srs_known(p["id"])
    key = f"ph_{s.ph_pos}_{s.ph_attempt}"
    mode = st.radio("วิธีฝึก", ["👂 Listen & Repeat", "🧠 Thai → English (Recall)"],
                    index=0 if is_new else 1, horizontal=True, key=f"mode_{key}")
    recall = mode.startswith("🧠")
    st.caption(f"{p['category']} · L{p['level']} · {'🆕 วลีใหม่ — ฟังแล้วพูดตามก่อน' if is_new else '🔁 ทบทวน'}")

    if recall:
        st.markdown(f"## 🇹🇭 {p['th_cue']}")
        st.caption("พูดเป็นภาษาอังกฤษออกมาเลย (ช่อง ___ เติมเนื้อหาอะไรก็ได้) — ไม่ต้องตรงตัวอักษร แค่ความหมายถูกและฟังเป็นธรรมชาติ")
        target = p["en"]
        if s.ph_res is None:
            with st.expander("🙈 ดูเฉลย (ถ้าเปิดดู ให้ให้คะแนนตัวเองเป็น Again)"):
                st.write(p["en"])
    else:
        slot = ""
        if "___" in p["en"]:
            slot = st.text_input("เติมช่อง ___ ด้วยเรื่องของคุณ", value="something", key=f"slot_{key}")
        target = fill_slots(p["en"], slot)
        st.markdown(f"## 🇬🇧 {target}")
        st.caption(f"🇹🇭 {p['th_cue']}" + (f" · {p['notes_th']}" if p.get("notes_th") else ""))
        play_tts(target, f"tts_{key}")

    if s.ph_res is None:
        audio = audio_picker(key, allow_upload=False)
        if audio and st.button("ตรวจ", type="primary", key=f"btn_{key}"):
            res = run_with_spinner(audio_bytes=audio[0], filename=audio[1],
                                   mode="phrase_recall" if recall else "phrase_listen", part=p["id"],
                                   question=p["th_cue"] if recall else target,
                                   reference_text=None if recall else target, use_azure=not recall)
            if res:
                if recall:
                    with st.spinner("กำลังตัดสิน..."):
                        res["judge"] = judge_recall(p, res["transcript"])
                else:
                    cov = coverage(target, res["transcript"])
                    res["judge"] = {"meaning_ok": cov >= 0.6, "naturalness": None, "coverage": cov,
                                    "better": target, "error_type": "none", "engine": "listen"}
                res["target"], res["recall"] = target, recall
                s.ph_res = res
                st.rerun()
        return
    show_phrase_result(p, s.ph_res, key)


def show_phrase_result(p, res, key):
    s = st.session_state
    j, target = res["judge"], res["target"]
    st.audio(str(res["wav"]))
    st.caption(f"เครื่องได้ยิน: “{res['transcript'] or '(ไม่ได้ยินอะไรเลย)'}”")
    if res["recall"]:
        nat = f" · ความเป็นธรรมชาติ {j['naturalness']}/5" if j.get("naturalness") else ""
        if j["meaning_ok"]:
            st.success(f"✅ ความหมายถูก{nat}" + (" · คำพูดของคุณใช้ได้เลย" if j.get("user_version_ok") else ""))
        else:
            st.error(f"❌ ยังไม่ถูก{nat}")
        st.markdown(f"**วลีอ้างอิง:** {p['en']}")
        if j.get("better") and normalize(j["better"]) != normalize(p["en"]):
            st.markdown(f"**เวอร์ชันที่เป็นธรรมชาติจากคำพูดของคุณ:** {j['better']}")
        if j.get("engine") == "fuzzy":
            st.markdown(html_fallback_words(whisper_pron_fallback(
                res["words"], p["en"].replace("___", " ").replace("  ", " "))), unsafe_allow_html=True)
        if j.get("tip_th"):
            st.info("💡 " + j["tip_th"])
        if j.get("ai_error"):
            st.caption(f"(AI ใช้ไม่ได้: {j['ai_error']} — ตรวจแบบเทียบคำแทน)")
        play_tts(fill_slots(j.get("better") or p["en"], "something"), f"ans_{key}")
        if not j["meaning_ok"] and st.button("✋ ฉันพูดถูกแล้ว (เครื่องฟัง/ตัดสินผิด)", key=f"ovr_{key}"):
            j.update(meaning_ok=True, override=True, user_version_ok=True)
            st.rerun()
    else:
        st.markdown(f"พูดครบ {j['coverage']:.0%} ของประโยค")
        show_pronunciation(res, key)

    # --- Re-do: พูดซ้ำหลังเห็นคำตอบ ---
    st.markdown("**🔁 Re-do** — ฟังแบบที่ถูก แล้วพูดซ้ำอีกรอบ (ช่วงนี้แหละที่ได้เรียนจริง)")
    redo_target = fill_slots(j.get("better") or target, "something") if res["recall"] else target
    if s.ph_redo is None:
        audio = audio_picker(f"{key}_redo", allow_upload=False)
        if audio and st.button("ตรวจรอบ Re-do", key=f"btn_{key}_redo"):
            r2 = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="phrase_redo", part=p["id"],
                                  question=redo_target, reference_text=redo_target, use_azure=not res["recall"],
                                  parent_id=res["session_id"])
            if r2:
                s.ph_redo = dict(res=r2, cov=coverage(redo_target, r2["transcript"]))
                st.rerun()
    else:
        r2 = s.ph_redo
        st.caption(f"Re-do ได้ยิน: “{r2['res']['transcript']}” — ตรงประโยคเป้าหมาย {r2['cov']:.0%}")
        if r2["res"]["azure"]["ok"] and res["azure"]["ok"]:
            st.caption(f"Azure pron score: {res['azure']['pron_score']} → {r2['res']['azure']['pron_score']}")

    # --- ให้คะแนนตัวเอง → อัปเดต SRS ---
    suggested = suggest_grade(j)
    st.markdown(f"**ให้คะแนนตัวเอง** (ระบบแนะนำ: {suggested})")
    labels = {"Again": "❌ Again — นึกไม่ออก", "Hard": "😓 Hard — นึกนาน", "Good": "🙂 Good", "Easy": "😎 Easy"}
    cols = st.columns(4)
    for col, g in zip(cols, labels):
        if col.button(labels[g], key=f"g_{key}_{g}", width="stretch",
                      type="primary" if g == suggested else "secondary"):
            finish_phrase(p, res, j, g)
            st.rerun()


def finish_phrase(p, res, j, grade):
    s = st.session_state
    due = srs_update(p["id"], grade)
    az = res["azure"]
    db_save_phrase_review(p["id"], "recall" if res["recall"] else "listen", res["transcript"],
                          int(bool(j["meaning_ok"])), j.get("naturalness"),
                          az.get("accuracy") if az["ok"] else None, grade)
    if j.get("error_type") not in (None, "none") and not j.get("override"):
        db_log_errors("phrase_recall", [{"error_type": j["error_type"], "said": res["transcript"],
                                         "better": j.get("better", ""), "explanation": j.get("tip_th", "")}])
    if grade == "Again":
        s.ph_queue.append(p["id"])          # วนกลับมาอีกรอบท้ายคิว
    s.ph_pos += 1
    s.ph_res, s.ph_redo = None, None
    s.ph_attempt += 1
    st.toast(f"บันทึกแล้ว — ทบทวนครั้งต่อไป {due.isoformat()}")


def substitution_drill():
    st.caption("วลีเดิม เปลี่ยนเนื้อหาในช่อง ___ ทุกรอบ → ใช้ได้ยืดหยุ่น ไม่ฟังเหมือนท่อง")
    s = st.session_state
    lvl = current_level()
    df = phrases_df()
    df = df[df["en"].str.contains("___", regex=False) & (df["level"] <= lvl + 1)]
    if df.empty:
        st.info("ยังไม่มีวลีที่มีช่อง ___")
        return
    df = df.sort_values("reps", ascending=False, na_position="last")
    ids = list(df["id"])
    pid = st.selectbox("วลี", ids, format_func=lambda i: f"{df.set_index('id').loc[i, 'en']}", key="sub_pid")
    p = phrase_by_id(pid)
    st_ = s.setdefault("sub", {"pid": None})
    if st_["pid"] != pid or st.button("🎲 เปลี่ยนไอเดีย / รอบถัดไป", key="sub_next"):
        st_.update(pid=pid, idea=random.choice(SLOT_IDEAS), round=st_.get("round", 0) + 1, res=None)
    st.markdown(f"## {p['en']}")
    st.caption(f"🇹🇭 {p['th_cue']}")
    st.info(f"💡 ไอเดียเติมช่อง: **{st_['idea']}** — หรือใช้เรื่องงานจริงของคุณเองดีที่สุด")
    if st_["res"] is None:
        audio = audio_picker(f"sub_{st_['round']}", allow_upload=False)
        if audio and st.button("ตรวจ", type="primary", key=f"sub_btn_{st_['round']}"):
            res = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="substitution",
                                   part=pid, question=p["en"], use_azure=False)
            if res:
                with st.spinner("กำลังตัดสิน..."):
                    res["judge"] = judge_recall(p, res["transcript"])
                db_save_phrase_review(pid, "substitution", res["transcript"],
                                      int(bool(res["judge"]["meaning_ok"])), res["judge"].get("naturalness"),
                                      None, None)
                st_["res"] = res
                st.rerun()
        return
    res, j = st_["res"], st_["res"]["judge"]
    st.caption(f"เครื่องได้ยิน: “{res['transcript']}”")
    (st.success if j["meaning_ok"] else st.error)(
        ("✅ ใช้ได้" if j["meaning_ok"] else "❌ ยังไม่ถูก") +
        (f" · ความเป็นธรรมชาติ {j['naturalness']}/5" if j.get("naturalness") else ""))
    if j.get("better"):
        st.markdown(f"**แบบที่ดีกว่า:** {j['better']}")
        play_tts(fill_slots(j["better"], st_["idea"]), f"sub_tts_{st_['round']}")
    if j.get("tip_th"):
        st.info("💡 " + j["tip_th"])
    st.caption("กด 🎲 เพื่อรอบถัดไปด้วยเนื้อหาใหม่ — แนะนำ 3–5 รอบต่อวลี")


def add_my_phrase():
    st.markdown("วลีที่ **นึกไม่ออกตอนคุยจริง** → เก็บไว้ที่นี่ แล้วจะเข้าคิวฝึกเอง")
    lvl = current_level()
    th = st.text_input("อยากพูดว่าอะไร (ภาษาไทย)", placeholder="เช่น ขอเลื่อนประชุมไปบ่ายสองได้ไหม", key="my_th")
    ctx = st.text_input("สถานการณ์ (ไม่บังคับ)", placeholder="เช่น คุยกับลูกค้าทางโทรศัพท์", key="my_ctx")
    ok, why = llm_ready()
    if st.button("✨ ให้ AI เสนอวิธีพูด 3 แบบ", disabled=not (ok and th.strip()), key="my_ai"):
        with st.spinner("AI กำลังคิด..."):
            st.session_state["my_sug"] = llm_json(SUGGEST_PROMPT.format(th=th, ctx=ctx or "-"),
                                                  SUGGEST_SCHEMA, tier="fast")
            st.session_state["my_sug_th"] = th
    if not ok:
        st.caption(f"({why}) — พิมพ์ภาษาอังกฤษเองได้ด้านล่าง")
    sug = st.session_state.get("my_sug")
    if sug:
        if "error" in sug:
            st.warning(sug["error"])
        else:
            for i, o in enumerate(sug["options"]):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"**{o['register']}** — {o['en']}  \n<small>{o['note_th']}</small>",
                            unsafe_allow_html=True)
                if c2.button("💾 เก็บ", key=f"my_save_{i}"):
                    phrase_add(o["en"], st.session_state["my_sug_th"], f"ของฉัน: {sug['category']}",
                               min(max(sug["level"], 1), 5), "user", o["register"], o["note_th"])
                    st.toast("เก็บเข้าคลังแล้ว — จะเข้าคิวฝึกเร็ว ๆ นี้")
    with st.expander("✍️ เพิ่มเองแบบพิมพ์ทั้งสองภาษา"):
        with st.form("my_manual", clear_on_submit=True):
            en = st.text_input("English (ใช้ ___ แทนส่วนที่เปลี่ยนได้)")
            th2 = st.text_input("คำใบ้ภาษาไทย")
            cat = st.text_input("หมวด", value="ของฉัน")
            level = st.slider("เลเวล", 1, 5, lvl)
            if st.form_submit_button("บันทึก") and en.strip() and th2.strip():
                phrase_add(en.strip(), th2.strip(), cat, level, "user")
                st.success("บันทึกแล้ว")


def phrase_library():
    df = phrases_df()
    learned = (df["interval_days"] >= LEARNED_INTERVAL_DAYS).sum()
    c = st.columns(4)
    c[0].metric("วลีทั้งหมด", len(df))
    c[1].metric("เริ่มฝึกแล้ว", int(df["reps"].notna().sum()))
    c[2].metric("✅ ใช้ได้แล้ว", int(learned), help=f"ทบทวนห่างกัน ≥ {LEARNED_INTERVAL_DAYS} วัน")
    c[3].metric("ครบกำหนดวันนี้", int((df["due_date"].notna() & (df["due_date"] <= today_iso())).sum()))
    cats = ["ทั้งหมด"] + sorted(df["category"].unique())
    cat = st.selectbox("หมวด", cats, key="lib_cat")
    qtxt = st.text_input("ค้นหา", key="lib_q")
    view = df if cat == "ทั้งหมด" else df[df["category"] == cat]
    if qtxt:
        view = view[view["en"].str.contains(qtxt, case=False) | view["th_cue"].str.contains(qtxt, case=False)]
    st.dataframe(view[["en", "th_cue", "category", "level", "source", "reps", "interval_days", "due_date"]]
                 .rename(columns={"en": "English", "th_cue": "ไทย", "category": "หมวด", "level": "L",
                                  "source": "ที่มา", "reps": "ทวนสำเร็จ", "interval_days": "ห่าง (วัน)",
                                  "due_date": "ครบกำหนด"}), hide_index=True, width="stretch")


# ---------------------------- Role-play ----------------------------
def clean_reply(text):
    text = (text or "").strip()
    ended = "[END]" in text
    text = re.sub(r"\[END\]|\*+|#+", "", text).strip()
    return text, ended


def start_roleplay(sc, lvl, parent=None):
    system = ROLEPLAY_SYSTEM.format(ai_role=sc["ai_role"], title=sc["title"], level=lvl, goal=sc["goal"],
                                    difficulty=ROLEPLAY_DIFFICULTY[lvl], turns=ROLEPLAY_TURNS_BY_LEVEL[lvl])
    msgs = [{"role": "user", "content": "[The scene begins now. Say your opening line in character.]"}]
    with st.spinner("AI กำลังเริ่มบทสนทนา..."):
        reply, err = llm_chat(system, msgs)
    if err:
        st.error(err)
        return
    reply, ended = clean_reply(reply)
    msgs.append({"role": "assistant", "content": reply})
    st.session_state["rp"] = dict(sc=sc, level=lvl, system=system, msgs=msgs, done=ended, feedback=None,
                                  turns=[{"speaker": "ai", "text": reply}], parent=parent, autoplay=0,
                                  uid=dt.datetime.now().strftime("%H%M%S"), saved=set(), error=None)


def roleplay_user_turn(rp, audio):
    sc, lvl = rp["sc"], rp["level"]
    with st.spinner("ถอดเสียง → AI กำลังตอบ..."):
        wav = save_audio_as_wav(audio[0], audio[1], "roleplay")
        transcript, words, dur = transcribe(wav)
        if not words:
            rp["error"] = "ไม่ได้ยินเสียงพูด ลองอัดใหม่"
            return
        m = compute_metrics(words, dur)
        last_ai = next(t["text"] for t in reversed(rp["turns"]) if t["speaker"] == "ai")
        db_save_session("roleplay", sc["id"], last_ai, wav, transcript, m, False, None)
        slim = {k: m[k] for k in ("duration_sec", "wpm", "mlr", "n_pauses", "longest_pause", "n_fillers")}
        rp["turns"].append({"speaker": "user", "text": transcript, "metrics": slim, "wav": str(wav)})
        content = transcript
        n_user = sum(t["speaker"] == "user" for t in rp["turns"])
        if n_user >= ROLEPLAY_TURNS_BY_LEVEL[lvl] + 2:
            content += "\n[Director: wrap up the scene now in one or two sentences and end with [END].]"
        rp["msgs"].append({"role": "user", "content": content})
        reply, err = llm_chat(rp["system"], rp["msgs"])
    if err:
        rp["error"] = err
        return
    reply, ended = clean_reply(reply)
    rp["msgs"].append({"role": "assistant", "content": reply})
    rp["turns"].append({"speaker": "ai", "text": reply})
    rp["autoplay"], rp["done"], rp["error"] = len(rp["turns"]) - 1, ended, None


def roleplay_summary(rp):
    user = [t for t in rp["turns"] if t["speaker"] == "user"]
    fb = rp["feedback"] or {}
    avg = lambda k: round(sum(t["metrics"][k] for t in user) / len(user), 1) if user else 0  # noqa: E731
    return {"ประโยคที่พูด": len(user), "WPM เฉลี่ย": avg("wpm"), "MLR เฉลี่ย": avg("mlr"),
            "Filler รวม": sum(t["metrics"]["n_fillers"] for t in user),
            "วลีเป้าหมายที่ใช้": len(fb.get("target_phrases_used", [])), "roleplay_id": rp.get("db_id")}


def roleplay_feedback(rp):
    sc = rp["sc"]
    targets = [p["en"] for p in (phrase_by_id(x) for x in sc["targets"]) if p]
    transcript = "\n".join(("PARTNER: " if t["speaker"] == "ai" else "USER: ") + t["text"] for t in rp["turns"])
    metrics = [t["metrics"] for t in rp["turns"] if t["speaker"] == "user"]
    fb = llm_json(ROLEPLAY_FB_PROMPT.format(title=sc["title"], goal=sc["goal"], level=rp["level"],
                                            targets=targets or "none", metrics=metrics,
                                            transcript=transcript, lang_rule=lang_rule()),
                  ROLEPLAY_FB_SCHEMA, tier="main")
    if "error" not in fb:
        db_log_errors("roleplay", fb["errors"])
    with db_connect() as conn:
        cur = conn.execute("INSERT INTO roleplays(created_at, scenario_id, level, n_turns, transcript_json, "
                           "feedback_json, parent_id) VALUES (?,?,?,?,?,?,?)",
                           (now_iso(), sc["id"], rp["level"], len(metrics),
                            json.dumps(rp["turns"], ensure_ascii=False), json.dumps(fb, ensure_ascii=False),
                            (rp["parent"] or {}).get("roleplay_id")))
        rp["db_id"] = cur.lastrowid
    return fb


def tab_roleplay():
    ok, why = llm_ready()
    if not ok:
        st.warning(f"Role-play ต้องใช้ AI — {why}")
        st.markdown("**ทางเลือกฟรี:** ติดตั้ง [Ollama](https://ollama.com) แล้วรัน `ollama pull qwen2.5:7b` "
                    "จากนั้นเปิดแอปใหม่ ระบบจะใช้อัตโนมัติ  \n**ทางเลือกเสียเงิน (ถูกมาก):** ตั้ง `ANTHROPIC_API_KEY` "
                    f"— คู่สนทนาใช้ {CLAUDE_MODEL_FAST}")
        return
    s = st.session_state
    lvl = current_level()
    rp = s.get("rp")
    if rp is None:
        choose_scenario(lvl)
        return
    render_roleplay(rp)


def choose_scenario(lvl):
    src = st.radio("Scenario", ["📚 จากคลัง", "✍️ สร้างเอง (สถานการณ์งานจริงของคุณ)"], horizontal=True, key="rp_src")
    if src.startswith("📚"):
        opts = [sc for sc in SCENARIOS if sc[5] <= lvl + 1]
        i = st.selectbox("เลือกสถานการณ์", range(len(opts)), key="rp_pick",
                         format_func=lambda i: f"[{opts[i][1]}] {opts[i][2]}  (L{opts[i][5]}+)")
        sc = dict(zip(["id", "cat", "title", "ai_role", "goal", "min_level", "targets"], opts[i]))
    else:
        title = st.text_input("ชื่อสถานการณ์", placeholder="เช่น ลูกค้าถามว่าทำไม generator ต้องเทสโหลดทุกเดือน", key="rp_t")
        role = st.text_input("AI เล่นเป็นใคร (อังกฤษ)", placeholder="a facility manager who wants to cut costs", key="rp_r")
        goal = st.text_input("เป้าหมายของคุณ (อังกฤษหรือไทย)", placeholder="convince them monthly load tests are necessary", key="rp_g")
        sc = dict(id="custom", cat="custom", title=title or "Custom", ai_role=role or "a colleague",
                  goal=goal or "have a natural conversation", min_level=1, targets=[])
    st.markdown(f"**🎯 เป้าหมาย:** {sc['goal']}  \n**AI เป็น:** {sc['ai_role']}  \n"
                f"**ความยาว:** ~{ROLEPLAY_TURNS_BY_LEVEL[lvl]} รอบ · ระดับความยาก L{lvl}")
    targets = [p for p in (phrase_by_id(x) for x in sc["targets"]) if p]
    if targets:
        st.markdown("**วลีเป้าหมาย** (พยายามใช้ระหว่างคุย):")
        for p in targets:
            st.markdown(f"- {p['en']}  <small style='color:#868e96'>— {p['th_cue']}</small>", unsafe_allow_html=True)
    st.caption("ระหว่างคุย AI จะไม่แก้ภาษา (ให้คุยลื่น ๆ) — จบแล้วค่อยสรุป feedback แล้วให้คุยรอบใหม่ (Re-do)")
    if st.button("▶️ เริ่มคุย", type="primary", key="rp_start"):
        start_roleplay(sc, lvl)
        st.rerun()


def render_roleplay(rp):
    s = st.session_state
    sc = rp["sc"]
    st.markdown(f"#### 🎭 {sc['title']}" + ("  · 🔁 Re-do" if rp["parent"] else ""))
    st.caption(f"AI เป็น: {sc['ai_role']} · เป้าหมาย: {sc['goal']}")
    targets = [p for p in (phrase_by_id(x) for x in sc["targets"]) if p]
    if targets:
        st.caption("วลีเป้าหมาย: " + " · ".join(p["en"] for p in targets))
    if rp["parent"] and s.get("rp_focus") and not rp["done"]:
        st.info(f"🎯 โฟกัสรอบนี้: {s['rp_focus']}")
    hide = st.checkbox("🙈 ซ่อนข้อความของ AI (ฝึกฟังอย่างเดียว)", key="rp_hide")
    for i, t in enumerate(rp["turns"]):
        with st.chat_message("assistant" if t["speaker"] == "ai" else "user"):
            if t["speaker"] == "ai":
                if hide and not rp["done"]:
                    st.caption("(ข้อความถูกซ่อน — ฟังเสียง)")
                else:
                    st.write(t["text"])
                play_tts(t["text"], f"rp_{rp['uid']}_{i}", voice=TTS_VOICE_PARTNER,
                         autoplay=(i == rp.get("autoplay")))
            else:
                st.write(t["text"])
                m = t["metrics"]
                st.caption(f"{m['wpm']} WPM · MLR {m['mlr']} · หยุด {m['n_pauses']} ครั้ง "
                           f"(นานสุด {m['longest_pause']}s) · filler {m['n_fillers']}")
    rp["autoplay"] = None
    if rp.get("error"):
        st.warning(rp["error"])

    if not rp["done"]:
        n_user = sum(t["speaker"] == "user" for t in rp["turns"])
        audio = audio_picker(f"rp_{rp['uid']}_{len(rp['turns'])}", allow_upload=False)
        c = st.columns(3)
        if audio and c[0].button("📨 ส่ง", type="primary", key=f"rp_send_{len(rp['turns'])}"):
            roleplay_user_turn(rp, audio)
            st.rerun()
        if n_user and c[1].button("⏹️ จบและขอ feedback", key="rp_end"):
            rp["done"] = True
            st.rerun()
        if c[2].button("✖️ ยกเลิก", key="rp_cancel"):
            s.pop("rp")
            st.rerun()
        return

    if rp["feedback"] is None:
        with st.spinner("AI กำลังสรุป feedback..."):
            rp["feedback"] = roleplay_feedback(rp)
    show_roleplay_feedback(rp)
    c = st.columns(2)
    if c[0].button("🔁 คุยรอบใหม่ scenario เดิม (Re-do)", type="primary", key="rp_redo"):
        s["rp_focus"] = (rp["feedback"] or {}).get("redo_focus_th")
        start_roleplay(sc, rp["level"], parent=roleplay_summary(rp))
        st.rerun()
    if c[1].button("🆕 เลือก scenario ใหม่", key="rp_new"):
        s.pop("rp")
        s.pop("rp_focus", None)
        st.rerun()


def show_roleplay_feedback(rp):
    fb = rp["feedback"]
    st.divider()
    st.subheader("🧑‍🏫 Feedback หลังคุย")
    if "error" in fb:
        st.warning(fb["error"])
        return
    if rp["parent"]:
        now = roleplay_summary(rp)
        df = pd.DataFrame({"รอบแรก": rp["parent"], "Re-do": now}).drop("roleplay_id")
        df["เปลี่ยนแปลง"] = df["Re-do"] - df["รอบแรก"]
        st.markdown("**📊 ก่อน vs หลัง Re-do**")
        st.dataframe(df, width="stretch")
    st.success(f"👍 {fb['went_well_th']}")
    st.info(f"🎯 **สิ่งเดียวที่ต้องแก้ตอนคุยรอบใหม่:** {fb['redo_focus_th']}")
    if fb["rewrite"]:
        st.markdown("**ประโยคที่ควรพูดใหม่** (กด 💾 เพื่อเก็บไปฝึกในคลังวลี)")
        for i, r in enumerate(fb["rewrite"]):
            c1, c2 = st.columns([6, 1])
            c1.markdown(f"<s style='color:#868e96'>{r['said']}</s> → **{r['better']}**  \n"
                        f"<small>{r['why_th']}</small>", unsafe_allow_html=True)
            k = f"rw{i}"
            if c2.button("💾" if k not in rp["saved"] else "✅", key=f"rp_save_{rp['uid']}_{k}",
                         disabled=k in rp["saved"]):
                phrase_add(r["better"], f"พูดประโยคนี้ให้ถูก: “{r['said']}”", "จาก Role-play", rp["level"], "roleplay")
                rp["saved"].add(k)
                st.rerun()
    c = st.columns(2)
    c[0].markdown("**วลีเป้าหมายที่ใช้แล้ว:** " + (", ".join(fb["target_phrases_used"]) or "-"))
    c[1].markdown("**ยังไม่ได้ใช้:** " + (", ".join(fb["target_phrases_missed"]) or "-"))
    if fb["hesitation_points"]:
        st.markdown("**จุดที่ค้าง/ตอบช้า:** " + " · ".join(fb["hesitation_points"]))
    if fb["errors"]:
        st.dataframe(pd.DataFrame(fb["errors"]).rename(
            columns={"error_type": "ชนิด", "said": "ที่พูด", "better": "ควรพูด"}), hide_index=True, width="stretch")
    if fb["pronunciation_th"] and fb["pronunciation_th"] != "-":
        st.markdown(f"**การออกเสียง:** {fb['pronunciation_th']}")
    if fb["new_phrases"]:
        st.markdown("**วลีใหม่ที่ควรมีติดตัว**")
        for i, np_ in enumerate(fb["new_phrases"]):
            c1, c2 = st.columns([6, 1])
            c1.markdown(f"{np_['en']}  <small style='color:#868e96'>— {np_['th_cue']}</small>", unsafe_allow_html=True)
            k = f"np{i}"
            if c2.button("💾" if k not in rp["saved"] else "✅", key=f"rp_save_{rp['uid']}_{k}",
                         disabled=k in rp["saved"]):
                phrase_add(np_["en"], np_["th_cue"], f"จาก Role-play: {np_['situation']}", rp["level"], "roleplay")
                rp["saved"].add(k)
                st.rerun()


# ---------------------------- Shadowing & 4/3/2 ----------------------------
def tab_shadow_432():
    sub = st.radio("เมนู", ["🎧 Shadowing + Intonation", "⏱️ 4/3/2 Fluency"], horizontal=True,
                   key="sh_sub", label_visibility="collapsed")
    if sub.startswith("🎧"):
        shadowing()
    else:
        four_three_two()


def shadowing():
    st.caption("ฟังต้นฉบับ → พูดตามให้เหมือนทั้งจังหวะและทำนองเสียง → ดูกราฟ pitch ซ้อนกัน")
    lvl = current_level()
    src = st.radio("ต้นฉบับ", ["วลีจากคลัง", "ประโยค read-aloud", "พิมพ์เอง"], horizontal=True, key="sh_src")
    if src == "วลีจากคลัง":
        df = phrases_df()
        df = df[~df["en"].str.contains("___", regex=False) & (df["level"] <= lvl + 1)]
        df = df.sort_values("reps", ascending=False, na_position="last")
        text = st.selectbox("วลี", list(df["en"]), key="sh_phrase")
    elif src == "ประโยค read-aloud":
        text = st.selectbox("ประโยค", [x for v in READ_ALOUD_SENTENCES.values() for x in v], key="sh_ra")
    else:
        text = st.text_input("ประโยค", value="Let me walk you through the single line diagram.", key="sh_txt")
    speed = st.radio("ความเร็ว", ["ช้า (-20%)", "ปกติ"], horizontal=True, key="sh_speed")
    rate = "-20%" if speed.startswith("ช้า") else "+0%"
    st.markdown(f"## {text}")
    play_tts(text, "sh_ref", rate=rate)
    st.caption("เทคนิค: ฟัง 2–3 รอบก่อน → พูดพร้อมเสียง (เปิดลำโพงเบา ๆ) → แล้วอัดตอนพูดเองคนเดียว")

    audio = audio_picker("shadow", allow_upload=False)
    if audio and st.button("วิเคราะห์", type="primary", key="sh_btn"):
        res = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="shadowing", part=src,
                               question=text, reference_text=text)
        if res:
            try:
                ref_mp3 = tts_to_file(text, rate)
                ref_wav = ref_mp3.with_suffix(".wav")
                if not ref_wav.exists():
                    to_wav16k(ref_mp3, ref_wav)
                res["ref_wav"] = ref_wav
                res["ref_c"] = contour_semitones(pitch_contour(ref_wav))
                res["usr_c"] = contour_semitones(pitch_contour(res["wav"]))
            except Exception as e:
                res["pitch_error"] = str(e)
        st.session_state["shadow"] = res
    res = st.session_state.get("shadow")
    if not res:
        return
    st.audio(str(res["wav"]))
    st.caption(f"Whisper ได้ยิน: “{res['transcript']}”")
    if res.get("pitch_error"):
        st.warning(f"วิเคราะห์ pitch ไม่ได้: {res['pitch_error']}")
    elif res.get("ref_c") is not None and res.get("usr_c") is not None:
        import numpy as np
        ref_c, usr_c = res["ref_c"], res["usr_c"]
        both = ~np.isnan(ref_c) & ~np.isnan(usr_c)
        sim = float(np.corrcoef(ref_c[both], usr_c[both])[0, 1]) if both.sum() > 10 else float("nan")
        ref_dur = read_wav16k(res["ref_wav"])
        ref_sec = len(ref_dur[0]) / ref_dur[1]
        c = st.columns(3)
        c[0].metric("ทำนองเสียงตรงต้นฉบับ", "—" if np.isnan(sim) else f"{max(sim, 0) * 100:.0f}%",
                    help="correlation ของเส้น pitch (semitone) หลังปรับเวลาให้เท่ากัน — 70%+ ถือว่าดี")
        c[1].metric("ความยาวของคุณ", f"{res['metrics']['duration_sec']}s")
        c[2].metric("ความยาวต้นฉบับ", f"{ref_sec:.1f}s")
        st.markdown("**เส้นทำนองเสียง (semitone เทียบเสียงกลางของแต่ละคน)** — ขึ้น/ลงตรงกันไหม, stress อยู่ตรงไหน")
        st.line_chart(pd.DataFrame({"ต้นฉบับ": ref_c, "คุณ": usr_c}))
        if not np.isnan(sim):
            save_drill("shadow_intonation", text, res["transcript"], round(max(sim, 0) * 100))
    else:
        st.caption("เสียงสั้นหรือเบาเกินไป วิเคราะห์ pitch ไม่ได้")
    show_pronunciation(res, "shadow")


def four_three_two():
    st.caption("หัวข้อเดียว พูด 3 รอบ: 4 → 3 → 2 นาที — เนื้อหาเดิมแต่เวลาน้อยลง สมองจะบังคับให้พูดเร็วและลื่นขึ้น")
    s = st.session_state
    topic = st.selectbox("หัวข้อ", FOUR32_TOPICS + ["✍️ หัวข้อของฉัน"], key="f432_topic")
    if topic.startswith("✍️"):
        topic = st.text_input("หัวข้อ", key="f432_custom") or "My topic"
    data = s.setdefault("f432", {"topic": topic, "res": {}})
    if data["topic"] != topic:
        data.update(topic=topic, res={})
    for sec, label in [(240, "รอบ 1 — 4 นาที"), (180, "รอบ 2 — 3 นาที"), (120, "รอบ 3 — 2 นาที")]:
        with st.expander(label + (" ✅" if sec in data["res"] else ""), expanded=sec not in data["res"]):
            if st.button("⏱️ เริ่มจับเวลา", key=f"f432_t_{sec}"):
                s[f"f432_timer_{sec}"] = True
            if s.get(f"f432_timer_{sec}"):
                countdown(sec, "เวลา")
            audio = audio_picker(f"f432_{sec}_{len(data['res'])}", allow_upload=True)
            if audio and st.button("วิเคราะห์รอบนี้", type="primary", key=f"f432_b_{sec}"):
                res = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="432", part=f"{sec // 60}min",
                                       question=topic, use_azure=FOUR32_USE_AZURE)
                if res:
                    data["res"][sec] = res
                    s[f"f432_timer_{sec}"] = False
                    st.rerun()
            if sec in data["res"]:
                m = data["res"][sec]["metrics"]
                st.caption(f"{m['duration_sec']}s · {m['wpm']} WPM · MLR {m['mlr']} · หยุด {m['n_pauses']} · "
                           f"filler/นาที {m['fillers_per_min']}")
    if len(data["res"]) >= 2:
        rows = {f"{k // 60} นาที": {"WPM": v["metrics"]["wpm"], "MLR": v["metrics"]["mlr"],
                                     "Filler/นาที": v["metrics"]["fillers_per_min"],
                                     "จุดหยุด/นาที": round(v["metrics"]["n_pauses"] / max(v["metrics"]["duration_sec"] / 60, 0.1), 1)}
                for k, v in sorted(data["res"].items(), reverse=True)}
        df = pd.DataFrame(rows).T
        st.subheader("📊 เทียบ 3 รอบ")
        st.dataframe(df, width="stretch")
        st.bar_chart(df[["WPM", "MLR"]])
        if len(data["res"]) == 3:
            first, last = data["res"][240]["metrics"], data["res"][120]["metrics"]
            st.success(f"WPM {first['wpm']} → {last['wpm']} · MLR {first['mlr']} → {last['mlr']}")
    if data["res"] and st.button("🔄 เริ่มใหม่", key="f432_reset"):
        data["res"] = {}
        st.rerun()


# ---------------------------- Today ----------------------------
def count_today(sql, params=()):
    with db_connect() as conn:
        return conn.execute(sql, (today_iso() + "%", *params)).fetchone()[0]


def tab_today():
    lvl = current_level()
    name, cando = LEVEL_INFO[lvl]
    st.markdown(f"### เลเวล {lvl}: {name}\n<small>{cando}</small>", unsafe_allow_html=True)
    bucket = 2 if lvl <= 2 else 3 if lvl == 3 else 4

    n_drill = count_today("SELECT COUNT(*) FROM drill_results WHERE created_at LIKE ? AND "
                          "(category LIKE 'listen:%' OR category LIKE 'speak:%')")
    n_ra = count_today("SELECT COUNT(*) FROM sessions WHERE created_at LIKE ? AND mode='read_aloud'")
    n_rev = count_today("SELECT COUNT(*) FROM phrase_reviews WHERE created_at LIKE ? AND mode IN ('recall','listen')")
    n_sh = count_today("SELECT COUNT(*) FROM sessions WHERE created_at LIKE ? AND mode='shadowing'")
    n_free = count_today("SELECT COUNT(*) FROM sessions WHERE created_at LIKE ? AND mode IN ('432','free_talk','ielts')")
    n_rp = count_today("SELECT COUNT(*) FROM roleplays WHERE created_at LIKE ?")
    sec_today = count_today("SELECT COALESCE(SUM(duration_sec),0) FROM sessions WHERE created_at LIKE ?")
    queue = build_phrase_queue(lvl)
    done = [n_drill >= 10 or n_ra >= 3, n_rev >= 8 or (n_rev > 0 and not queue), n_sh >= 3, n_free >= 1, n_rp >= 1]
    detail = [f"minimal pairs {n_drill} ข้อ · read-aloud {n_ra} ครั้ง", f"ทบทวนวันนี้ {n_rev} · ค้างในคิว {len(queue)}",
              f"{n_sh} ครั้ง", f"{n_free} ครั้ง", f"{n_rp} ครั้ง"]

    c = st.columns(4)
    c[0].metric("แผนวันนี้", f"{sum(done)} / {len(done)}")
    c[1].metric("พูดไปแล้ววันนี้", f"{sec_today / 60:.1f} นาที")
    c[2].metric("วลีรอฝึก", len(queue))
    c[3].metric("🔥 Streak", f"{streak_days()} วัน")

    st.markdown("#### 📋 แผนฝึกวันนี้")
    total = 0
    for (label, tab, m12, m3, m45), ok, d in zip(DAILY_PLAN, done, detail):
        mins = {2: m12, 3: m3, 4: m45}[bucket]
        total += mins
        st.markdown(f"{'✅' if ok else '⬜'} **{label}** — {mins} นาที · <small>แท็บ {tab} · {d}</small>",
                    unsafe_allow_html=True)
    st.caption(f"รวม ~{total} นาที · ทุกกิจกรรมจบด้วย Re-do · สัปดาห์ละครั้ง: role-play งานจริงยาว ๆ + ดูกราฟ "
               + ("· ตั้งแต่ L2 ขึ้นไป หาโอกาสคุยกับคนจริงสัปดาห์ละครั้ง" if lvl >= 2 else ""))
    if all(done):
        st.success("🎉 ครบแผนวันนี้แล้ว เก่งมาก!")

    time_capsule_section()

    st.markdown("#### ⬆️ ความพร้อมเลื่อนเลเวล")
    show_level_check(lvl)

    with db_connect() as conn:
        rows = conn.execute("SELECT error_type, COUNT(*) FROM error_log WHERE drilled=0 AND error_type NOT IN "
                            "('none','other') GROUP BY error_type HAVING COUNT(*) >= ?",
                            (ERROR_REPEAT_THRESHOLD,)).fetchall()
    if rows:
        st.warning("🔁 Error ที่เกิดซ้ำ: " + ", ".join(f"{t} ×{n}" for t, n in rows) +
                   " — ไปที่แท็บ Progress → Error log เพื่อสร้าง drill เฉพาะจุด")


def streak_days():
    with db_connect() as conn:
        days = {r[0][:10] for r in conn.execute("SELECT created_at FROM sessions")}
    streak, day = 0, dt.date.today()
    if day.isoformat() not in days:
        day -= dt.timedelta(days=1)            # ยังไม่ได้ฝึกวันนี้ ไม่ตัด streak
    while day.isoformat() in days:
        streak += 1
        day -= dt.timedelta(days=1)
    return streak


def time_capsule_section():
    month = dt.date.today().strftime("%Y-%m")
    with db_connect() as conn:
        done = {r[0] for r in conn.execute("SELECT question_idx FROM time_capsule WHERE created_at LIKE ?",
                                           (month + "%",))}
    if len(done) >= len(TIME_CAPSULE_QUESTIONS):
        st.caption("⏳ Time Capsule เดือนนี้ทำครบแล้ว — ฟังเทียบพัฒนาการได้ที่แท็บ Progress")
        return
    with st.expander(f"⏳ Time Capsule ประจำเดือน ({len(done)}/{len(TIME_CAPSULE_QUESTIONS)}) — "
                     "ตอบคำถามชุดเดิมทุกเดือน แล้วฟังเทียบกับเดือนแรก", expanded=not done):
        for i, q in enumerate(TIME_CAPSULE_QUESTIONS):
            if i in done:
                st.markdown(f"✅ ~~{q}~~")
                continue
            st.markdown(f"**{i + 1}. {q}** (ตอบประมาณ 1 นาที)")
            audio = audio_picker(f"tc_{i}", allow_upload=False)
            if audio and st.button("บันทึกคำตอบ", key=f"tc_btn_{i}"):
                res = run_with_spinner(audio_bytes=audio[0], filename=audio[1], mode="time_capsule",
                                       part=str(i), question=q)
                if res:
                    with db_connect() as conn:
                        conn.execute("INSERT INTO time_capsule(created_at, question_idx, session_id) VALUES (?,?,?)",
                                     (now_iso(), i, res["session_id"]))
                    st.rerun()


# ---------------------------- Progress ----------------------------
def tab_progress():
    with db_connect() as conn:
        df = pd.read_sql_query(
            """SELECT s.*, f.band_overall, f.band_fc, f.band_lr, f.band_gra, f.band_p,
                      p.pron_score, p.accuracy AS azure_accuracy, p.prosody AS azure_prosody
               FROM sessions s LEFT JOIN feedback f ON f.session_id = s.id
               LEFT JOIN pron_scores p ON p.session_id = s.id ORDER BY s.id""", conn)
        reviews = pd.read_sql_query("SELECT * FROM phrase_reviews", conn)
        errors = pd.read_sql_query("SELECT * FROM error_log ORDER BY id DESC", conn)
        levels = pd.read_sql_query("SELECT * FROM level_history ORDER BY created_at DESC", conn)
        n_rp = conn.execute("SELECT COUNT(*) FROM roleplays").fetchone()[0]
    if df.empty:
        st.info("ยังไม่มีข้อมูล ลองฝึกสัก session ก่อน")
        return

    df["date"] = pd.to_datetime(df["created_at"]).dt.date
    ph = phrases_df()
    c = st.columns(5)
    c[0].metric("🔥 Streak", f"{streak_days()} วัน")
    c[1].metric("เวลาพูดสะสม", f"{df['duration_sec'].sum() / 3600:.1f} ชม.",
                help="ขึ้นหนึ่งระดับ CEFR ใช้ราว 200 ชั่วโมงของการฝึกทุกแบบ (รวมฟัง/อ่าน) — นี่นับเฉพาะเวลาที่พูด")
    c[2].metric("จำนวน session", len(df))
    c[3].metric("✅ วลีที่ใช้ได้แล้ว", int((ph["interval_days"] >= LEARNED_INTERVAL_DAYS).sum()),
                help=f"ทบทวนห่างกัน ≥ {LEARNED_INTERVAL_DAYS} วัน")
    c[4].metric("Role-play", n_rp)

    t1, t2, t3, t4 = st.tabs(["📈 ความคล่อง & การออกเสียง", "📚 วลี", "🔁 Error log", "⏳ Time Capsule"])
    with t1:
        fl = df[df["mode"].isin(FLUENCY_MODES) & (df["duration_sec"] >= 15)]
        if fl.empty:
            st.caption("ยังไม่มี session พูดอิสระ (Free talk / IELTS / 4/3/2 / role-play)")
        else:
            daily = fl.groupby("date")[["wpm", "mlr", "fillers_per_min"]].mean()
            st.markdown("**ความเร็วและความคล่อง** (เฉลี่ยรายวัน จากการพูดอิสระ ≥ 15 วิ)")
            st.line_chart(daily[["wpm", "mlr"]])
            st.markdown("**Filler ต่อนาที** (ยิ่งต่ำยิ่งดี)")
            st.line_chart(daily[["fillers_per_min"]])
        if df["band_overall"].notna().any():
            st.markdown("**Band ประมาณการ (IELTS)**")
            st.line_chart(df.groupby("date")[["band_fc", "band_lr", "band_gra", "band_p"]].mean())
        if df["pron_score"].notna().any():
            st.markdown("**คะแนนการออกเสียง (Azure)**")
            st.line_chart(df.groupby("date")[["pron_score", "azure_accuracy", "azure_prosody"]].mean())
        if not levels.empty:
            st.markdown("**ประวัติเลเวล**")
            st.dataframe(levels, hide_index=True, width="stretch")
    with t2:
        if reviews.empty:
            st.caption("ยังไม่ได้ฝึกวลี")
        else:
            reviews["date"] = pd.to_datetime(reviews["created_at"]).dt.date
            st.markdown("**จำนวนครั้งที่ฝึกวลีต่อวัน**")
            st.bar_chart(reviews.groupby("date").size().rename("ครั้ง"))
            rc = reviews[reviews["mode"] == "recall"]
            if not rc.empty:
                st.markdown("**อัตราดึงวลีได้ (Recall) รายวัน**")
                st.line_chart(rc.groupby("date")["judged_ok"].mean().rename("recall_rate"))
            hard = (ph[ph["lapses"].fillna(0) > 0].sort_values("lapses", ascending=False)
                    [["en", "th_cue", "lapses", "due_date"]].head(15))
            if not hard.empty:
                st.markdown("**วลีที่ลืมบ่อยที่สุด**")
                st.dataframe(hard, hide_index=True, width="stretch")
    with t3:
        error_log_section(errors)
    with t4:
        time_capsule_compare()

    st.download_button("⬇️ Export CSV (sessions)", df.to_csv(index=False).encode("utf-8-sig"),
                       "speaking_progress.csv", "text/csv")


def error_log_section(errors):
    if errors.empty:
        st.caption("ยังไม่มี error — จะเก็บอัตโนมัติจาก feedback ของ AI (Recall, Role-play, IELTS)")
        return
    errors["week"] = pd.to_datetime(errors["created_at"]).dt.to_period("W").astype(str)
    real = errors[~errors["error_type"].isin(["none"])]
    st.markdown("**ชนิด error ที่เจอบ่อย**")
    st.bar_chart(real.groupby("error_type").size().sort_values(ascending=False).rename("ครั้ง"))
    st.markdown("**Error ต่อสัปดาห์** (อยากเห็นเส้นลดลง)")
    st.line_chart(real.pivot_table(index="week", columns="error_type", values="id", aggfunc="count").fillna(0))

    pending = real[(real["drilled"] == 0) & (real["error_type"] != "other")].groupby("error_type").size()
    pending = pending[pending >= ERROR_REPEAT_THRESHOLD]
    if not pending.empty:
        st.markdown(f"**🛠️ สร้าง drill เฉพาะจุด** (error ที่เกิด ≥ {ERROR_REPEAT_THRESHOLD} ครั้ง)")
        ok, why = llm_ready()
        if not ok:
            st.caption(why)
        for etype, n in pending.items():
            if st.button(f"สร้าง drill: {etype} (×{n})", key=f"drill_{etype}", disabled=not ok):
                ex = real[real["error_type"] == etype].head(8)
                examples = "\n".join(f"- {r.said} -> {r.better}" for r in ex.itertuples())
                with st.spinner("AI กำลังสร้าง drill..."):
                    d = llm_json(DRILL_PROMPT.format(etype=etype, examples=examples), DRILL_SCHEMA, tier="fast")
                if "error" in d:
                    st.warning(d["error"])
                else:
                    for it in d["items"]:
                        phrase_add(it["en"], it["th_cue"], f"Error drill: {etype}", current_level(), "error_drill")
                    with db_connect() as conn:
                        conn.execute("UPDATE error_log SET drilled=1 WHERE error_type=?", (etype,))
                    st.success(f"เพิ่ม {len(d['items'])} ประโยคเข้าคิวฝึกแล้ว — {d['explain_th']}")
    st.markdown("**ล่าสุด**")
    st.dataframe(errors[["created_at", "source", "error_type", "said", "better", "explanation"]].head(40),
                 hide_index=True, width="stretch")


def time_capsule_compare():
    with db_connect() as conn:
        tc = pd.read_sql_query(
            """SELECT t.question_idx, t.created_at, s.audio_path, s.wpm, s.mlr, s.fillers_per_min,
                      s.n_pauses, p.pron_score
               FROM time_capsule t JOIN sessions s ON s.id = t.session_id
               LEFT JOIN pron_scores p ON p.session_id = s.id ORDER BY t.created_at""", conn)
    if tc.empty:
        st.caption("ยังไม่มี — ทำได้ที่แท็บ Today (เดือนละครั้ง)")
        return
    for i, q in enumerate(TIME_CAPSULE_QUESTIONS):
        rows = tc[tc["question_idx"] == i]
        if rows.empty:
            continue
        st.markdown(f"**{i + 1}. {q}**")
        first, last = rows.iloc[0], rows.iloc[-1]
        cols = st.columns(2)
        for col, r, label in [(cols[0], first, "ครั้งแรก"), (cols[1], last, "ล่าสุด")]:
            col.caption(f"{label} · {r['created_at'][:10]} · {r['wpm']} WPM · MLR {r['mlr']} · "
                        f"filler/นาที {r['fillers_per_min']}" + (f" · pron {r['pron_score']}" if pd.notna(r['pron_score']) else ""))
            if Path(r["audio_path"]).exists():
                col.audio(r["audio_path"])
        if len(rows) == 1:
            st.caption("มีครั้งเดียว — เดือนหน้าจะเริ่มเทียบได้")


# ---------------------------- main ----------------------------
def sidebar():
    with st.sidebar:
        st.header("🎚️ เลเวลของฉัน")
        lvl = current_level()
        new = st.selectbox("เลเวล", [1, 2, 3, 4, 5], index=lvl - 1,
                           format_func=lambda i: f"L{i} {LEVEL_INFO[i][0]}", key="sb_level")
        if new != lvl:
            set_level(new, "ปรับเอง")
            st.rerun()
        st.caption(LEVEL_INFO[new][1])
        st.header("สถานะระบบ")
        ok, why = llm_ready()
        st.write("Whisper:", WHISPER_MODEL)
        st.write("AI:", f"✅ {why}" if ok else "❌ ปิด")
        if not ok:
            st.caption(why)
        elif llm_provider() == "claude":
            st.caption(f"เร็ว/ถูก: {CLAUDE_MODEL_FAST} · ละเอียด: {CLAUDE_MODEL}")
        st.write("Azure:", "✅ พร้อม" if azure_available()[0] else "❌ ใช้ Whisper แทน")
        if azure_available()[0]:
            st.write(f"Azure เดือนนี้: {azure_minutes_this_month():.1f} / {AZURE_MONTHLY_BUDGET_MIN} นาที")


def main():
    st.set_page_config(page_title="Speaking Coach", page_icon="🎙️", layout="wide")
    st.title("🎙️ Speaking Coach")
    st.caption("พูดเยอะ → ได้ feedback เร็ว → พูดซ้ำ (Re-do) → เห็นพัฒนาการ")
    sidebar()
    tabs = st.tabs(["📅 Today", "📚 Phrases", "🎭 Role-play", "🔊 Pronunciation", "🎧 Shadowing & 4/3/2",
                    "🗣️ Free talk", "📝 IELTS", "📈 Progress"])
    for tab, fn in zip(tabs, [tab_today, tab_phrases, tab_roleplay, tab_pronunciation, tab_shadow_432,
                              tab_free_talk, tab_ielts, tab_progress]):
        with tab:
            fn()


if __name__ == "__main__":
    main()
