#!/usr/bin/env python3
"""
app.py - Contextual Personal Assistant

A minimal prototype of a Contextual Personal Assistant as a FastAPI web service:
- Ingestion & Organization Agent: turns free text notes into structured Cards
- Envelope classification: groups cards into Envelopes using embeddings similarity
- User Context management persisted in SQLite
- Thinking Agent with enhanced rule-based insights
- REST API endpoints

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload
    # Visit http://127.0.0.1:8000/docs for interactive API docs
"""

import sqlite3
import json
import os
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, date, timedelta
import numpy as np
import re

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import spacy
import dateparser
import uvicorn

# ---------- Configuration ----------
DB_PATH = "assistant.db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # fast, small, good for semantic similarity
ENVELOPE_SIMILARITY_THRESHOLD = 0.50  # Lowered from 0.65 for better grouping

# ---------- Load NLP Models (global singletons) ----------
try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    raise RuntimeError("spaCy model en_core_web_sm is not installed. Run: python -m spacy download en_core_web_sm") from e

try:
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
except Exception as e:
    raise RuntimeError(f"Failed to load embedding model {EMBEDDING_MODEL_NAME}. Check your internet connection and try again.") from e

# ---------- Pydantic Models ----------
class NoteRequest(BaseModel):
    note: str

class CardResponse(BaseModel):
    card_id: int
    created_new_envelope: bool
    envelope_id: int
    envelope_score: float
    card_type: str
    extracted_date: Optional[str]
    extracted_time: Optional[str]

class Envelope(BaseModel):
    id: int
    name: str
    topic_keywords: List[str]
    created_at: str

class Card(BaseModel):
    id: int
    type: str
    description: str
    date: Optional[str]
    time: Optional[str]
    assignee: Optional[str]
    context_keywords: List[str]
    envelope_id: Optional[int]
    created_at: str

class UserContext(BaseModel):
    active_projects: List[str]
    contacts: List[str]
    upcoming_deadlines: List[str]
    themes: List[str]

class Insight(BaseModel):
    conflicts: List[Dict]
    merge_suggestions: List[Dict]
    next_steps: List[Dict]
    overdue_tasks: List[Dict]
    orphaned_contacts: List[Dict]
    priority_tasks: List[Dict]
    potential_duplicates: List[Dict]

# ---------- Database helpers ----------
def init_db(path: str = DB_PATH):
    """Initialize SQLite DB and tables if they don't exist."""
    try:
        con = sqlite3.connect(path)
        cur = con.cursor()
        # cards: store structured notes
        cur.execute("""
        CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT,
            description TEXT,
            date TEXT,
            time TEXT,
            assignee TEXT,
            context_keywords TEXT,
            envelope_id INTEGER,
            embedding BLOB,
            created_at TEXT
        )
        """)
        # envelopes: group cards
        cur.execute("""
        CREATE TABLE IF NOT EXISTS envelopes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            topic_keywords TEXT,
            embedding BLOB,
            created_at TEXT
        )
        """)
        # user_context: single-row JSON blob
        cur.execute("""
        CREATE TABLE IF NOT EXISTS user_context (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            context_json TEXT
        )
        """)
        # ensure single context row exists
        cur.execute("INSERT OR IGNORE INTO user_context (id, context_json) VALUES (1, ?)", (json.dumps({
            "active_projects": [],
            "contacts": [],
            "upcoming_deadlines": [],
            "themes": []
        }),))
        con.commit()
    except Exception as e:
        raise RuntimeError(f"Database initialization failed: {e}") from e
    finally:
        con.close()

def to_bytes(np_array: np.ndarray) -> bytes:
    return np_array.tobytes()

def from_bytes(b: bytes, dtype=np.float32) -> np.ndarray:
    return np.frombuffer(b, dtype=dtype)

# ---------- Relative Date Fallback ----------
def parse_relative_date(text: str, base_date: date) -> Optional[date]:
    """Fallback parser for common relative dates."""
    lower = text.lower()
    
    # Handle today/tonight/this evening
    if any(phrase in lower for phrase in ['today', 'this evening', 'tonight']):
        return base_date
    
    # Handle tomorrow
    if 'tomorrow' in lower:
        return base_date + timedelta(days=1)
    
    # Handle next week
    if 'next week' in lower:
        return base_date + timedelta(days=7)
    
    # Handle this week
    if 'this week' in lower:
        return base_date
    
    # Handle next month
    if 'next month' in lower:
        next_month = base_date.replace(day=1) + timedelta(days=32)
        return next_month.replace(day=1)
    
    # Handle this month
    if 'this month' in lower:
        return base_date
    
    # Handle specific days of the week
    days_map = {'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3,
                'friday': 4, 'saturday': 5, 'sunday': 6}
    
    if 'next ' in lower:
        parts = lower.split('next ', 1)[1].split()
        if parts and parts[0] in days_map:
            target = days_map[parts[0]]
            current = base_date.weekday()
            days_ahead = (target - current) % 7
            if days_ahead == 0:
                days_ahead = 7
            return base_date + timedelta(days=days_ahead)
    
    return None

def extract_time(text: str) -> Optional[str]:
    """Extract time from text in various formats."""
    # Common time patterns
    patterns = [
        r'\b(\d{1,2}):(\d{2})\s*(am|pm|AM|PM)\b',  # 2:30 PM
        r'\b(\d{1,2})\s*(am|pm|AM|PM)\b',  # 2 PM
        r'\b(\d{1,2}):(\d{2})\b',  # 14:30 or 2:30 (24-hour)
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0)
    
    return None

# ---------- NLP & utility functions ----------
def preprocess_text(text: str) -> str:
    """Clean and normalize input text."""
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty")
    return " ".join(text.strip().split())

def detect_card_type(text: str, has_temporal: bool) -> str:
    """
    Enhanced heuristic classifier:
    - if explicit reminder words -> Reminder
    - if action verb (comprehensive list) -> Task
    - if just temporal without action -> Reminder
    - else -> Idea/Note
    """
    doc = nlp(text)
    text_lower = text.lower()
    
    # Check for explicit reminder-specific words
    reminder_keywords = {"remember", "remind", "don't forget", "pickup", "pick up"}
    has_reminder_keyword = any(keyword in text_lower for keyword in reminder_keywords)
    
    # If explicit reminder keyword, it's a reminder
    if has_reminder_keyword:
        return "Reminder"
    
    # Comprehensive action verbs list (expanded)
    action_verbs = {
        # Communication
        "call", "email", "text", "message", "contact", "reach", "phone",
        "notify", "inform", "tell", "ask", "discuss", "talk",
        
        # Scheduling & Planning
        "schedule", "meet", "arrange", "plan", "organize", "coordinate",
        "book", "reserve", "set up", "setup",
        
        # Task completion
        "finish", "complete", "start", "begin", "initiate", "launch",
        "deliver", "submit", "send", "share", "upload", "post",
        
        # Creation & Development
        "create", "make", "build", "develop", "design", "draft",
        "write", "compose", "prepare", "generate", "produce",
        
        # Review & Analysis
        "review", "check", "verify", "validate", "confirm", "approve",
        "analyze", "evaluate", "assess", "examine", "inspect", "test",
        "research", "investigate", "study", "explore", "look into",
        
        # Updates & Changes
        "update", "modify", "change", "edit", "revise", "improve",
        "fix", "repair", "resolve", "address", "handle",
        
        # Purchases & Transactions
        "buy", "purchase", "order", "get", "acquire", "obtain",
        "pay", "invoice", "bill",
        
        # Presentations & Meetings
        "present", "demonstrate", "show", "pitch", "propose",
        "attend", "join", "participate",
        
        # Management
        "assign", "delegate", "allocate", "distribute", "manage",
        "track", "monitor", "follow up", "follow-up", "followup"
    }
    
    has_action = False
    
    # Check lemmas of verbs
    for tok in doc:
        if tok.pos_ == "VERB" and tok.lemma_.lower() in action_verbs:
            has_action = True
            break
    
    # Also check raw text for multi-word verbs
    for verb in action_verbs:
        if verb in text_lower:
            has_action = True
            break
    
    # If has action verb, it's a task (regardless of date)
    if has_action:
        return "Task"
    
    # If has temporal info but no action, it's a reminder
    if has_temporal:
        return "Reminder"
    
    # Otherwise, it's just an idea/note
    return "Idea/Note"

def extract_entities(text: str) -> Tuple[Optional[str], Optional[str], Optional[str], List[str], bool]:
    """
    Returns (date_iso, time_str, assignee, keywords, has_temporal)
    - date_iso: string ISO date if parseable (yyyy-mm-dd) else None
    - time_str: extracted time if found
    - assignee: first PERSON or ORG found, else None
    - keywords: list of meaningful entities and noun chunks
    - has_temporal: whether temporal expression was found
    """
    doc = nlp(text)
    base_date = date.today()
    
    # Extract assignee (prioritize PERSON over ORG)
    assignee = None
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            assignee = ent.text
            break
    if not assignee:
        for ent in doc.ents:
            if ent.label_ == "ORG":
                assignee = ent.text
                break
    
    # Check for temporal entities
    has_temporal = any(ent.label_ in ("DATE", "TIME") for ent in doc.ents)
    
    # Extract time
    time_str = extract_time(text)
    if time_str:
        has_temporal = True
    
    # Enhanced date extraction with dateparser
    settings = {
        'PREFER_DATES_FROM': 'future',
        'RELATIVE_BASE': datetime.combine(base_date, datetime.min.time()),
        'STRICT_PARSING': False,
        'PREFER_DAY_OF_MONTH': 'first'
    }
    
    # Try dateparser first
    parsed = dateparser.parse(text, settings=settings)
    date_iso = None
    
    if parsed:
        date_iso = parsed.date().isoformat()
        has_temporal = True
    else:
        # Fallback for relative dates
        relative = parse_relative_date(text, base_date)
        if relative:
            date_iso = relative.isoformat()
            has_temporal = True
    
    # Improved Keywords: Use spacy tokens (NOUN/VERB, no stops)
    # Filter out temporal and action-only keywords
    keywords = set()
    
    # Temporal keywords to exclude from envelopes
    temporal_keywords = {
        'today', 'tomorrow', 'tonight', 'yesterday', 'morning', 'evening',
        'afternoon', 'night', 'week', 'month', 'year', 'day', 'monday',
        'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
        'next', 'last', 'this'
    }
    
    # Add non-temporal entities
    for ent in doc.ents:
        if ent.label_ not in ("DATE", "TIME") and len(ent.text) > 2:
            keyword = ent.text.lower()
            if keyword not in temporal_keywords:
                keywords.add(keyword)
    
    # Add nouns
    for tok in doc:
        if tok.pos_ == "NOUN" and not tok.is_stop and len(tok.lemma_) > 2:
            keyword = tok.lemma_.lower()
            if keyword not in temporal_keywords:
                keywords.add(keyword)
    
    # Add important verbs (but mark them separately for envelope filtering)
    for tok in doc:
        if tok.pos_ == "VERB" and tok.lemma_.lower() not in ("be", "have", "do"):
            keyword = tok.lemma_.lower()
            if keyword not in temporal_keywords:
                keywords.add(keyword)
    
    return date_iso, time_str, assignee, sorted(list(keywords)), has_temporal

def compute_embedding(text: str) -> np.ndarray:
    """Generate normalized embedding for text."""
    try:
        emb = embed_model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)
    except Exception as e:
        raise RuntimeError(f"Embedding computation failed: {e}") from e

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings."""
    if a is None or b is None:
        return 0.0
    # Embeddings are normalized so dot product == cosine similarity
    return float(np.dot(a, b))

# ---------- DB operations ----------
def insert_card(card: Dict[str, Any]) -> int:
    """Insert a card into the database."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        cur.execute("""
        INSERT INTO cards (type, description, date, time, assignee, context_keywords, envelope_id, embedding, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            card.get("type"),
            card.get("description"),
            card.get("date"),
            card.get("time"),
            card.get("assignee"),
            json.dumps(card.get("context_keywords", [])),
            card.get("envelope_id"),
            to_bytes(card["embedding"]),
            datetime.utcnow().isoformat()
        ))
        con.commit()
        card_id = cur.lastrowid
        return card_id
    except Exception as e:
        raise RuntimeError(f"Failed to insert card: {e}") from e
    finally:
        con.close()

def get_envelopes() -> List[Dict[str, Any]]:
    """Retrieve all envelopes from database."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        cur.execute("SELECT id, name, topic_keywords, embedding, created_at FROM envelopes")
        rows = cur.fetchall()
        
        envs = []
        for r in rows:
            emb = from_bytes(r[3]) if r[3] else None
            envs.append({
                "id": r[0],
                "name": r[1],
                "topic_keywords": json.loads(r[2]) if r[2] else [],
                "embedding": emb,
                "created_at": r[4]
            })
        return envs
    except Exception as e:
        raise RuntimeError(f"Failed to retrieve envelopes: {e}") from e
    finally:
        con.close()

def insert_envelope(name: str, topic_keywords: List[str], embedding: np.ndarray) -> int:
    """Insert a new envelope into the database."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        cur.execute("""
        INSERT INTO envelopes (name, topic_keywords, embedding, created_at)
        VALUES (?, ?, ?, ?)
        """, (name, json.dumps(topic_keywords), to_bytes(embedding), datetime.utcnow().isoformat()))
        con.commit()
        env_id = cur.lastrowid
        return env_id
    except Exception as e:
        raise RuntimeError(f"Failed to insert envelope: {e}") from e
    finally:
        con.close()

def get_cards(envelope_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Retrieve cards, optionally filtered by envelope."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        if envelope_id is None:
            cur.execute("SELECT id, type, description, date, time, assignee, context_keywords, envelope_id, created_at FROM cards ORDER BY created_at DESC")
        else:
            cur.execute("SELECT id, type, description, date, time, assignee, context_keywords, envelope_id, created_at FROM cards WHERE envelope_id = ? ORDER BY created_at DESC", (envelope_id,))
        rows = cur.fetchall()
        
        cards = []
        for r in rows:
            cards.append({
                "id": r[0],
                "type": r[1],
                "description": r[2],
                "date": r[3],
                "time": r[4],
                "assignee": r[5],
                "context_keywords": json.loads(r[6]) if r[6] else [],
                "envelope_id": r[7],
                "created_at": r[8]
            })
        return cards
    except Exception as e:
        raise RuntimeError(f"Failed to retrieve cards: {e}") from e
    finally:
        con.close()

def get_user_context() -> Dict[str, Any]:
    """Retrieve current user context."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        cur.execute("SELECT context_json FROM user_context WHERE id = 1")
        row = cur.fetchone()
        
        if row:
            return json.loads(row[0])
        return {"active_projects": [], "contacts": [], "upcoming_deadlines": [], "themes": []}
    except Exception as e:
        raise RuntimeError(f"Failed to retrieve user context: {e}") from e
    finally:
        con.close()

def update_user_context(updates: Dict[str, Any]):
    """Update user context with new information."""
    try:
        ctx = get_user_context()
        
        # Merge lists while maintaining uniqueness
        for k, v in updates.items():
            if isinstance(v, list):
                existing = ctx.get(k, [])
                # Preserve order and uniqueness
                seen = set(existing)
                for item in v:
                    if item not in seen:
                        existing.append(item)
                        seen.add(item)
                ctx[k] = existing
            else:
                ctx[k] = v
        
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        cur.execute("UPDATE user_context SET context_json = ? WHERE id = 1", (json.dumps(ctx),))
        con.commit()
    except Exception as e:
        raise RuntimeError(f"Failed to update user context: {e}") from e
    finally:
        con.close()

# ---------- Envelope classification ----------
def find_best_envelope(embedding: np.ndarray, keywords: List[str]) -> Tuple[Optional[int], float]:
    """Find the most similar existing envelope using both embedding and keyword overlap."""
    envs = get_envelopes()
    
    if not envs:
        return None, 0.0
    
    best_id = None
    best_score = 0.0
    
    for env in envs:
        # Embedding similarity
        env_emb = env.get("embedding")
        if env_emb is not None:
            emb_score = cosine_similarity(embedding, env_emb)
        else:
            emb_score = 0.0
        
        # Keyword overlap
        env_keywords = set([k.lower() for k in env.get("topic_keywords", [])])
        card_keywords = set([k.lower() for k in keywords])
        
        if env_keywords and card_keywords:
            overlap = len(env_keywords.intersection(card_keywords))
            keyword_score = overlap / max(len(env_keywords), len(card_keywords))
        else:
            keyword_score = 0.0
        
        # Combined score (70% embedding, 30% keywords)
        combined_score = 0.7 * emb_score + 0.3 * keyword_score
        
        if combined_score > best_score:
            best_score = combined_score
            best_id = env["id"]
    
    return best_id, best_score

def generate_envelope_name_from_keywords(keywords: List[str]) -> str:
    """Generate a more meaningful envelope name from keywords, filtering temporal and action verbs."""
    if not keywords:
        return "Miscellaneous"
    
    # Filter out common action verbs and temporal terms
    action_verbs = {
        'call', 'buy', 'schedule', 'remember', 'pick', 'send', 'email', 'meet',
        'research', 'review', 'check', 'create', 'update', 'write', 'plan'
    }
    
    temporal_keywords = {
        'today', 'tomorrow', 'tonight', 'yesterday', 'morning', 'evening',
        'afternoon', 'night', 'week', 'month', 'year', 'day', 'monday',
        'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
        'next', 'last', 'this'
    }
    
    filtered = [k for k in keywords if k not in action_verbs and k not in temporal_keywords]
    
    if not filtered:
        # If all keywords are filtered, use the original keywords but prioritize nouns
        filtered = keywords
    
    # Sort by length descending for more specific terms first
    meaningful = sorted(filtered, key=len, reverse=True)[:2]
    
    if not meaningful:
        meaningful = keywords[:2]
    
    return " & ".join([m.title() for m in meaningful])

# ---------- High-level pipeline ----------
def process_note(text: str) -> Dict[str, Any]:
    """Main pipeline: process raw note into structured card."""
    # Validate and preprocess
    text_clean = preprocess_text(text)
    
    # Extract entities first to get temporal info
    date_iso, time_str, assignee, keywords, has_temporal = extract_entities(text_clean)
    
    # Determine card type using temporal info
    card_type = detect_card_type(text_clean, has_temporal)
    
    # Create description
    description = text_clean
    
    # Generate embedding
    emb_text = description + " " + " ".join(keywords)
    embedding = compute_embedding(emb_text)
    
    # Find or create envelope
    env_id, score = find_best_envelope(embedding, keywords)
    created_new = False
    
    if env_id is None or score < ENVELOPE_SIMILARITY_THRESHOLD:
        # Create new envelope
        name = generate_envelope_name_from_keywords(keywords)
        env_id = insert_envelope(name, keywords, embedding)
        created_new = True
    
    # Build and insert card
    card = {
        "type": card_type,
        "description": description,
        "date": date_iso,
        "time": time_str,
        "assignee": assignee,
        "context_keywords": keywords,
        "envelope_id": env_id,
        "embedding": embedding
    }
    card_id = insert_card(card)
    
    # Update user context
    context_updates = {}
    if assignee:
        context_updates["contacts"] = [assignee]
    if date_iso:
        context_updates["upcoming_deadlines"] = [date_iso]
    if keywords:
        # Limit theme growth to top 5 most meaningful keywords (filter out temporal/action)
        temporal_keywords = {
            'today', 'tomorrow', 'tonight', 'yesterday', 'morning', 'evening',
            'afternoon', 'night', 'week', 'month', 'year', 'day',
            'next', 'last', 'this'
        }
        meaningful_keywords = [k for k in keywords if k not in temporal_keywords][:5]
        context_updates["themes"] = meaningful_keywords
        # Add project name
        envs = get_envelopes()
        env_name = next((e["name"] for e in envs if e["id"] == env_id), None)
        if env_name:
            context_updates["active_projects"] = [env_name]
    
    if context_updates:
        update_user_context(context_updates)
    
    result = {
        "card_id": card_id,
        "created_new_envelope": created_new,
        "envelope_id": env_id,
        "envelope_score": score,
        "card_type": card_type,
        "extracted_date": date_iso,
        "extracted_time": time_str
    }
    return result

# ---------- Enhanced Thinking Agent ----------
def thinking_agent_run() -> Dict[str, Any]:
    """
    Enhanced thinking agent with sophisticated rules:
    1. Identifies conflicting tasks: same date & same assignee
    2. Recommends envelopes to merge if topic keywords overlap
    3. Suggests next steps for envelopes with only tasks
    4. Detects overdue tasks (past due dates)
    5. Identifies orphaned cards (assignee mentioned but no follow-up)
    6. Suggests task prioritization based on dates
    7. Detects potential duplicate tasks
    """
    cards = get_cards()
    envelopes = get_envelopes()
    today = date.today()
    
    insights = {
        "conflicts": [],
        "merge_suggestions": [],
        "next_steps": [],
        "overdue_tasks": [],
        "orphaned_contacts": [],
        "priority_tasks": [],
        "potential_duplicates": []
    }
    
    # 1. Detect conflicts: tasks with same date and assignee
    tasks = [c for c in cards if c["type"] in ("Task", "Reminder") and c["date"] and c["assignee"]]
    date_assignee_map = {}
    
    for t in tasks:
        key = (t["date"], t["assignee"])
        date_assignee_map.setdefault(key, []).append(t)
    
    for k, items in date_assignee_map.items():
        if len(items) > 1:
            conflict = {
                "date": k[0],
                "assignee": k[1],
                "tasks": [{"id": it["id"], "description": it["description"]} for it in items]
            }
            insights["conflicts"].append(conflict)
    
    # 2. Merge suggestions: envelopes with high keyword overlap
    for i, e1 in enumerate(envelopes):
        for j in range(i + 1, len(envelopes)):
            e2 = envelopes[j]
            
            set1 = set([str(x).lower() for x in e1.get("topic_keywords", [])])
            set2 = set([str(x).lower() for x in e2.get("topic_keywords", [])])
            
            if not set1 or not set2:
                continue
            
            intersection = set1.intersection(set2)
            overlap = len(intersection) / min(len(set1), len(set2))
            
            if overlap >= 0.5:
                insights["merge_suggestions"].append({
                    "envelope_a": {"id": e1["id"], "name": e1["name"]},
                    "envelope_b": {"id": e2["id"], "name": e2["name"]},
                    "overlap": round(overlap, 2),
                    "common_keywords": list(intersection)[:5]
                })
    
    # 3. Next steps: envelopes with tasks but no follow-up ideas
    for env in envelopes:
        env_cards = get_cards(env["id"])
        tasks_for_env = [c for c in env_cards if c["type"] in ("Task", "Reminder")]
        ideas = [c for c in env_cards if c["type"] == "Idea/Note"]
        
        if len(tasks_for_env) > 0 and len(ideas) == 0:
            insights["next_steps"].append({
                "envelope": {"id": env["id"], "name": env["name"]},
                "suggestion": f"Consider documenting learnings or planning next phase for '{env['name']}'"
            })
    
    # 4. Detect overdue tasks
    for card in cards:
        if card["type"] in ("Task", "Reminder") and card["date"]:
            try:
                card_date = date.fromisoformat(card["date"])
                if card_date < today:
                    days_overdue = (today - card_date).days
                    insights["overdue_tasks"].append({
                        "id": card["id"],
                        "description": card["description"],
                        "due_date": card["date"],
                        "days_overdue": days_overdue,
                        "assignee": card.get("assignee")
                    })
            except:
                pass
    
    # 5. Orphaned contacts: assignees mentioned but no recent tasks
    all_assignees = set()
    recent_assignees = set()
    
    for card in cards:
        if card.get("assignee"):
            all_assignees.add(card["assignee"])
            # Check if created in last 7 days
            try:
                created = datetime.fromisoformat(card["created_at"])
                if (datetime.utcnow() - created).days <= 7:
                    recent_assignees.add(card["assignee"])
            except:
                pass
    
    orphaned = all_assignees - recent_assignees
    for assignee in orphaned:
        assignee_cards = [c for c in cards if c.get("assignee") == assignee]
        insights["orphaned_contacts"].append({
            "assignee": assignee,
            "last_mention": max([c["created_at"] for c in assignee_cards]),
            "total_cards": len(assignee_cards)
        })
    
    # 6. Priority tasks: upcoming deadlines in next 3 days
    for card in cards:
        if card["type"] in ("Task", "Reminder") and card["date"]:
            try:
                card_date = date.fromisoformat(card["date"])
                days_until = (card_date - today).days
                if 0 <= days_until <= 3:
                    insights["priority_tasks"].append({
                        "id": card["id"],
                        "description": card["description"],
                        "due_date": card["date"],
                        "days_until": days_until,
                        "assignee": card.get("assignee"),
                        "urgency": "High" if days_until == 0 else "Medium"
                    })
            except:
                pass
    
    # 7. Potential duplicates: similar descriptions
    from difflib import SequenceMatcher
    
    for i, c1 in enumerate(cards):
        for j in range(i + 1, len(cards)):
            c2 = cards[j]
            # Compare descriptions
            similarity = SequenceMatcher(None, c1["description"].lower(), c2["description"].lower()).ratio()
            
            if similarity >= 0.7:  # 70% similar
                insights["potential_duplicates"].append({
                    "card_a": {"id": c1["id"], "description": c1["description"]},
                    "card_b": {"id": c2["id"], "description": c2["description"]},
                    "similarity": round(similarity, 2)
                })
    
    # Sort insights
    insights["overdue_tasks"].sort(key=lambda x: x["days_overdue"], reverse=True)
    insights["priority_tasks"].sort(key=lambda x: x["days_until"])
    
    return insights

# ---------- FastAPI App ----------
app = FastAPI(title="Contextual Personal Assistant API", description="A minimal prototype of a Contextual Personal Assistant", version="1.0.0")

@app.on_event("startup")
async def startup_event():
    """Initialize DB on startup."""
    init_db()

@app.post("/init", summary="Initialize the database")
async def api_init():
    """Initialize DB and models."""
    init_db()
    return {"message": "Database initialized successfully", "embedding_model": EMBEDDING_MODEL_NAME, "spacy_model": "en_core_web_sm", "threshold": ENVELOPE_SIMILARITY_THRESHOLD}

@app.post("/add", response_model=CardResponse, summary="Add a new note")
async def api_add(request: NoteRequest):
    """Process a raw note into a Card, assign Envelope, and update context."""
    if not request.note.strip():
        raise HTTPException(status_code=400, detail="Note cannot be empty")
    
    try:
        res = process_note(request.note)
        
        # Fetch envelope name
        envs = get_envelopes()
        env_name = next((e["name"] for e in envs if e["id"] == res["envelope_id"]), "Unknown")
        res["envelope_name"] = env_name
        
        return res
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cards", response_model=List[Card], summary="List cards")
async def api_list_cards(envelope_id: Optional[int] = Query(None, description="Filter cards by envelope ID")):
    """List all cards or cards in a specific envelope."""
    try:
        cards = get_cards(envelope_id)
        return cards
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/envelopes", response_model=List[Envelope], summary="List envelopes")
async def api_list_envelopes():
    """List all envelopes and their cards."""
    try:
        envs = get_envelopes()
        # Add card count to each envelope
        for env in envs:
            env["card_count"] = len(get_cards(env["id"]))
        return envs
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/context", response_model=UserContext, summary="Show user context")
async def api_show_context():
    """Display current user context."""
    try:
        ctx = get_user_context()
        return ctx
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/think", response_model=Insight, summary="Run thinking agent")
async def api_think():
    """Run the Enhanced Thinking Agent and display insights."""
    try:
        insights = thinking_agent_run()
        return insights
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)