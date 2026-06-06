import json
import csv
import argparse
from datetime import datetime, date
import math

# ── JD-derived signal lists ──────────────────────────────────────────────────

MUST_HAVE_SKILLS = {
    # embeddings / retrieval
    "sentence-transformers", "sentence transformers", "embeddings", "embedding",
    "semantic search", "dense retrieval", "vector search", "hybrid search",
    "bge", "e5", "openai embeddings",
    # vector DBs
    "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
    "elasticsearch", "vector database", "vector db",
    # ranking / IR
    "learning to rank", "ndcg", "mrr", "bm25", "information retrieval",
    "ranking", "re-ranking", "reranking",
    # core
    "python", "nlp", "natural language processing",
    "llm", "large language model", "transformer", "bert",
    "rag", "retrieval augmented generation",
}

NICE_HAVE_SKILLS = {
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetuning",
    "xgboost", "lightgbm", "a/b testing", "distributed systems",
    "pytorch", "tensorflow", "hugging face", "huggingface",
    "mlops", "model serving", "inference optimization",
    "spark", "kafka", "airflow",
}

DISQUALIFYING_TITLES = {
    "marketing manager", "operations manager", "hr manager", "content writer",
    "sales manager", "finance manager", "graphic designer", "ui designer",
    "ux designer", "mechanical engineer", "civil engineer", "hardware engineer",
    "accountant", "business analyst", "recruiter",
}

PURE_CONSULTING_COMPANIES = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mphasis", "hexaware",
    "l&t infotech", "ltimindtree",
}

INDIA_LOCATIONS = {
    "pune", "noida", "bangalore", "bengaluru", "mumbai", "delhi",
    "hyderabad", "chennai", "gurgaon", "gurugram", "india"
}

# ── Honeypot detection ───────────────────────────────────────────────────────

def is_honeypot(candidate):
    """
    Detect impossible profiles:
    - Claims experience at a company that started after their joining date
    - Expert in 10+ skills with 0 total experience months
    - Career timeline that adds up to more years than they've been alive
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    # Check 1: Skills with expert proficiency but 0 endorsements and 0 months
    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert"
        and s.get("endorsements", 0) == 0
        and s.get("duration_months", 0) == 0
    )
    if expert_zero >= 5:
        return True

    # Check 2: Total career months > years_of_experience * 12 + 24 (allow 2yr overlap)
    total_career_months = sum(c.get("duration_months", 0) for c in career)
    yoe = profile.get("years_of_experience", 0)
    if total_career_months > (yoe * 12 + 36) and yoe > 0:
        return True

    # Check 3: Current company start date before company could have existed
    # (heuristic: if someone claims 8+ years at a company but it's very small/new)
    for c in career:
        if c.get("is_current") and c.get("duration_months", 0) > 0:
            start_str = c.get("start_date", "")
            if start_str:
                try:
                    start = datetime.strptime(start_str[:10], "%Y-%m-%d").date()
                    today = date.today()
                    actual_months = (today.year - start.year) * 12 + (today.month - start.month)
                    claimed = c.get("duration_months", 0)
                    # If claimed duration is wildly off from actual (>24 months discrepancy)
                    if abs(claimed - actual_months) > 36:
                        return True
                except Exception:
                    pass

    # Check 4: Proficiency "expert" in >8 skills (keyword stuffer signal)
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count > 8:
        return True

    return False


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_skills(candidate):
    """Score based on JD must-have and nice-to-have skills."""
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    summary = (candidate.get("profile", {}).get("summary", "") or "").lower()

    # Build a text blob from career descriptions for semantic matching
    career_text = " ".join(
        (c.get("description", "") or "").lower() for c in career
    )
    all_text = summary + " " + career_text

    skill_names_lower = {s["name"].lower() for s in skills}

    # Must-have: score with endorsement and proficiency weighting
    must_score = 0.0
    must_matched = 0
    for skill in skills:
        name = skill["name"].lower()
        if name in MUST_HAVE_SKILLS:
            prof = skill.get("proficiency", "beginner")
            prof_w = {"beginner": 0.4, "intermediate": 0.7, "advanced": 1.0, "expert": 1.0}.get(prof, 0.5)
            end_w = min(skill.get("endorsements", 0) / 20.0, 1.0)
            dur_w = min(skill.get("duration_months", 0) / 24.0, 1.0)
            trust = 0.5 + 0.25 * end_w + 0.25 * dur_w
            must_score += prof_w * trust
            must_matched += 1

    # Also check career text for must-have concepts not listed as skills
    text_bonus = 0.0
    for kw in MUST_HAVE_SKILLS:
        if kw in all_text and kw not in skill_names_lower:
            text_bonus += 0.3

    must_score = min((must_score + text_bonus) / 6.0, 1.0)  # normalize to max ~6 must-haves

    # Nice-to-have
    nice_score = 0.0
    for skill in skills:
        name = skill["name"].lower()
        if name in NICE_HAVE_SKILLS:
            nice_score += 0.15
    nice_score = min(nice_score, 1.0)

    return 0.75 * must_score + 0.25 * nice_score


def score_career(candidate):
    """
    Score career trajectory:
    - Product company experience >> consulting
    - AI/ML/engineering title >> unrelated
    - Penalize pure consulting career
    - Penalize disqualifying titles in current role
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    current_title = (profile.get("current_title", "") or "").lower()

    # Hard penalize if current title is clearly disqualifying
    for dt in DISQUALIFYING_TITLES:
        if dt in current_title:
            return 0.05

    # AI/ML/engineering relevant title signals
    good_title_kws = [
        "ml engineer", "machine learning", "ai engineer", "data scientist",
        "nlp engineer", "research engineer", "software engineer", "backend engineer",
        "senior engineer", "staff engineer", "principal engineer", "tech lead",
        "data engineer", "platform engineer", "applied scientist",
    ]
    title_score = 0.0
    for kw in good_title_kws:
        if kw in current_title:
            title_score = 1.0
            break
        elif any(w in current_title for w in ["engineer", "scientist", "developer", "architect"]):
            title_score = 0.7

    # Career history: product company score
    total_months = sum(c.get("duration_months", 0) for c in career) or 1
    product_months = 0
    consulting_months = 0
    for c in career:
        company = (c.get("company", "") or "").lower()
        months = c.get("duration_months", 0)
        is_consulting = any(cc in company for cc in PURE_CONSULTING_COMPANIES)
        size = c.get("company_size", "") or ""
        # If company is small/medium and not consulting → product company
        if not is_consulting:
            product_months += months
        else:
            consulting_months += months

    # Penalize if career is >70% consulting
    consulting_ratio = consulting_months / total_months
    if consulting_ratio > 0.9:
        career_mix_score = 0.1
    elif consulting_ratio > 0.7:
        career_mix_score = 0.3
    elif consulting_ratio > 0.5:
        career_mix_score = 0.6
    else:
        career_mix_score = 1.0

    # Check if career descriptions mention production ML/AI systems
    prod_kws = [
        "production", "deployed", "shipped", "retrieval", "ranking",
        "embedding", "vector", "recommendation", "search", "llm",
        "nlp", "model serving", "inference", "a/b test",
    ]
    prod_score = 0.0
    for c in career:
        desc = (c.get("description", "") or "").lower()
        hits = sum(1 for kw in prod_kws if kw in desc)
        prod_score = max(prod_score, min(hits / 4.0, 1.0))

    return 0.35 * title_score + 0.35 * career_mix_score + 0.30 * prod_score


def score_experience(candidate):
    """Score years of experience — JD sweet spot is 5-9 years."""
    yoe = candidate.get("profile", {}).get("years_of_experience", 0) or 0
    if yoe < 2:
        return 0.1
    elif yoe < 4:
        return 0.4
    elif yoe < 5:
        return 0.7
    elif yoe <= 9:
        return 1.0
    elif yoe <= 12:
        return 0.8
    else:
        return 0.5


def score_location(candidate):
    """Score location — India preferred, Pune/Noida ideal."""
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    location = (profile.get("location", "") or "").lower()
    country = (profile.get("country", "") or "").lower()
    relocate = signals.get("willing_to_relocate", False)

    if "pune" in location or "noida" in location:
        return 1.0
    elif any(city in location for city in INDIA_LOCATIONS):
        return 0.85
    elif country == "india":
        return 0.8
    elif relocate:
        return 0.5
    else:
        return 0.2


def score_behavioral(candidate):
    """
    Compute behavioral availability multiplier from redrob_signals.
    Returns a value 0.3–1.0 that multiplies the base score.
    """
    sig = candidate.get("redrob_signals", {})
    today = date.today()

    # Recency: days since last active
    last_active_str = sig.get("last_active_date", "")
    recency_score = 0.5
    if last_active_str:
        try:
            last = datetime.strptime(last_active_str[:10], "%Y-%m-%d").date()
            days_ago = (today - last).days
            if days_ago < 14:
                recency_score = 1.0
            elif days_ago < 30:
                recency_score = 0.9
            elif days_ago < 60:
                recency_score = 0.75
            elif days_ago < 120:
                recency_score = 0.5
            elif days_ago < 180:
                recency_score = 0.3
            else:
                recency_score = 0.1
        except Exception:
            recency_score = 0.5

    # Response rate
    rr = sig.get("recruiter_response_rate", 0.5) or 0.5
    response_score = rr  # already 0-1

    # Open to work
    otw = 1.0 if sig.get("open_to_work_flag") else 0.6

    # Notice period penalty
    notice = sig.get("notice_period_days", 60) or 60
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.95
    elif notice <= 60:
        notice_score = 0.85
    elif notice <= 90:
        notice_score = 0.7
    else:
        notice_score = 0.5

    # GitHub activity (relevant for engineering role)
    gh = sig.get("github_activity_score", -1)
    if gh == -1:
        github_score = 0.4
    else:
        github_score = min(gh / 80.0, 1.0)

    # Interview completion rate
    icr = sig.get("interview_completion_rate", 0.5) or 0.5

    behavioral = (
        0.30 * recency_score +
        0.20 * response_score +
        0.15 * otw +
        0.15 * notice_score +
        0.10 * github_score +
        0.10 * icr
    )

    # Map to 0.3–1.0 range (never fully zero out a great candidate)
    return 0.3 + 0.7 * behavioral


def compute_final_score(candidate):
    """Combine all components into a single 0-1 score."""
    s_skill = score_skills(candidate)
    s_career = score_career(candidate)
    s_exp = score_experience(candidate)
    s_loc = score_location(candidate)
    behavioral_mult = score_behavioral(candidate)

    base = (
        0.40 * s_skill +
        0.30 * s_career +
        0.15 * s_exp +
        0.15 * s_loc
    )

    return round(base * behavioral_mult, 6), {
        "skill": s_skill,
        "career": s_career,
        "exp": s_exp,
        "loc": s_loc,
        "behavioral": behavioral_mult,
    }


def generate_reasoning(candidate, components):
    """Generate a specific, honest 1-2 sentence reasoning for each candidate."""
    profile = candidate.get("profile", {})
    sig = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])

    title = profile.get("current_title", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")
    rr = sig.get("recruiter_response_rate", 0)
    notice = sig.get("notice_period_days", 60)
    last_active = sig.get("last_active_date", "")
    otw = sig.get("open_to_work_flag", False)

    # Top matched must-have skills
    matched = [
        s["name"] for s in skills
        if s["name"].lower() in MUST_HAVE_SKILLS
        and s.get("proficiency") in ("intermediate", "advanced", "expert")
    ][:3]

    parts = []

    # Primary: title + experience + key skills
    if matched:
        parts.append(
            f"{title} with {yoe:.1f} yrs experience; "
            f"matched JD skills: {', '.join(matched)}"
        )
    else:
        parts.append(f"{title} with {yoe:.1f} yrs experience")

    # Secondary: behavioral + concerns
    concerns = []
    if rr < 0.3:
        concerns.append(f"low recruiter response rate ({rr:.0%})")
    if notice > 90:
        concerns.append(f"long notice period ({notice}d)")

    today = date.today()
    days_ago = None
    if last_active:
        try:
            last = datetime.strptime(last_active[:10], "%Y-%m-%d").date()
            days_ago = (today - last).days
        except Exception:
            pass

    if days_ago and days_ago > 180:
        concerns.append(f"inactive {days_ago}d")

    loc_note = f"{location}-based" if location else ""
    avail_note = "open to work" if otw else "not marked open"

    second = []
    if loc_note:
        second.append(loc_note)
    if avail_note:
        second.append(avail_note)
    if concerns:
        second.append("concerns: " + "; ".join(concerns))

    if second:
        parts.append("; ".join(second) + ".")
    else:
        parts.append(".")

    return " ".join(parts)


# ── Main ranking pipeline ────────────────────────────────────────────────────

def rank_candidates(candidates_path, out_path):
    print(f"Loading candidates from {candidates_path}...")
    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))

    print(f"Loaded {len(candidates)} candidates. Scoring...")

    scored = []
    honeypot_count = 0

    for c in candidates:
        cid = c.get("candidate_id", "")

        if is_honeypot(c):
            honeypot_count += 1
            scored.append((0.0, cid, c, {
                "skill": 0, "career": 0, "exp": 0, "loc": 0, "behavioral": 0
            }))
            continue

        score, comps = compute_final_score(c)
        scored.append((score, cid, c, comps))

    print(f"Detected {honeypot_count} honeypot candidates (excluded from top 100).")

    # Sort: descending score, tie-break by candidate_id ascending
    # candidate_id is "CAND_XXXXXXX" — sort numerically for correct ascending order
    def sort_key(x):
        cid_num = int(x[1].replace("CAND_", "")) if x[1].startswith("CAND_") else 0
        return (-x[0], cid_num)
    scored.sort(key=sort_key)

    top100 = scored[:100]

    # Validate scores are non-increasing
    for i in range(len(top100) - 1):
        if top100[i][0] < top100[i + 1][0]:
            # Shouldn't happen after sort, but defensive
            pass

    print(f"Writing top 100 to {out_path}...")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_idx, (score, cid, cand, comps) in enumerate(top100, start=1):
            reasoning = generate_reasoning(cand, comps)
            # Use enough decimal places to preserve sort order for tie-break detection
            writer.writerow([cid, rank_idx, f"{score:.6f}", reasoning])

    print(f"Done. Top candidate: {top100[0][1]} (score={top100[0][0]:.4f})")
    print(f"Score range: {top100[-1][0]:.4f} – {top100[0][0]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Redrob Hackathon Candidate Ranker")
    parser.add_argument("--candidates", default="./candidates.jsonl",
                        help="Path to candidates.jsonl file")
    parser.add_argument("--out", default="./submission.csv",
                        help="Output CSV path")
    args = parser.parse_args()
    rank_candidates(args.candidates, args.out)


if __name__ == "__main__":
    main()
