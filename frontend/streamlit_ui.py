# streamlit_ui.py
import streamlit as st
import requests

BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Contextual Personal Assistant", layout="wide")

st.title("🧠 Contextual Personal Assistant")

# ---------------- Add a new note ----------------
st.header("Add a New Note")
note_input = st.text_area("Enter your note here:")

if st.button("Process Note"):
    if not note_input.strip():
        st.warning("Please enter a note.")
    else:
        with st.spinner("Processing note..."):
            try:
                response = requests.post(f"{BASE_URL}/add", json={"note": note_input})
                if response.status_code == 200:
                    res = response.json()
                    st.success("Note processed successfully!")
                    st.json(res)
                else:
                    st.error(f"Error: {response.json().get('detail')}")
            except Exception as e:
                st.error(f"Failed to connect to backend: {e}")

st.markdown("---")

# ---------------- List Envelopes ----------------
st.header("📦 Envelopes")
if st.button("Load Envelopes"):
    with st.spinner("Fetching envelopes..."):
        try:
            response = requests.get(f"{BASE_URL}/envelopes")
            if response.status_code == 200:
                envelopes = response.json()
                if not envelopes:
                    st.info("No envelopes yet.")
                for env in envelopes:
                    st.subheader(f"{env['name']} (ID: {env['id']}, Cards: {env.get('card_count',0)})")
                    st.write("**Topic Keywords:**", ", ".join(env.get("topic_keywords", [])))
            else:
                st.error("Failed to fetch envelopes.")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")

st.markdown("---")

# ---------------- List Cards ----------------
st.header("📝 Cards")
if st.button("Load Cards"):
    with st.spinner("Fetching cards..."):
        try:
            response = requests.get(f"{BASE_URL}/cards")
            if response.status_code == 200:
                cards = response.json()
                if not cards:
                    st.info("No cards yet.")
                for card in cards:
                    st.subheader(f"Card ID: {card['id']} ({card['type']})")
                    st.write("**Description:**", card['description'])
                    st.write("**Envelope ID:**", card.get('envelope_id'))
                    st.write("**Assignee:**", card.get('assignee'))
                    st.write("**Date:**", card.get('date'))
                    st.write("**Time:**", card.get('time'))
                    st.write("**Keywords:**", ", ".join(card.get('context_keywords', [])))
            else:
                st.error("Failed to fetch cards.")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")

st.markdown("---")

# ---------------- Show User Context ----------------
st.header("👤 User Context")
if st.button("Show User Context"):
    with st.spinner("Fetching user context..."):
        try:
            response = requests.get(f"{BASE_URL}/context")
            if response.status_code == 200:
                context = response.json()
                st.json(context)
            else:
                st.error("Failed to fetch user context.")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")

st.markdown("---")

# ---------------- Thinking Agent ----------------
st.header("🤔 Thinking Agent Insights")

def render_insights_natural(insights: dict) -> str:
    lines = []

    if insights.get("conflicts"):
        lines.append("⚠️ Conflicting Tasks Detected:")
        for c in insights["conflicts"]:
            task_list = "; ".join([t["description"] for t in c["tasks"]])
            lines.append(f"- {c['assignee']} has multiple tasks on {c['date']}: {task_list}")

    if insights.get("merge_suggestions"):
        lines.append("\n🔗 Suggested Envelope Merges:")
        for m in insights["merge_suggestions"]:
            lines.append(f"- Merge '{m['envelope_a']['name']}' and '{m['envelope_b']['name']}' (common keywords: {', '.join(m['common_keywords'])})")

    if insights.get("next_steps"):
        lines.append("\n➡️ Suggested Next Steps:")
        for n in insights["next_steps"]:
            lines.append(f"- {n['suggestion']}")

    if insights.get("overdue_tasks"):
        lines.append("\n⏰ Overdue Tasks:")
        for t in insights["overdue_tasks"]:
            lines.append(f"- '{t['description']}' assigned to {t.get('assignee')} is overdue by {t['days_overdue']} days (due {t['due_date']})")

    if insights.get("priority_tasks"):
        lines.append("\n🔥 Priority Tasks (upcoming deadlines):")
        for p in insights["priority_tasks"]:
            lines.append(f"- '{p['description']}' due in {p['days_until']} days (assignee: {p.get('assignee')}, urgency: {p['urgency']})")

    if not lines:
        return "No significant insights found."
    return "\n".join(lines)


if st.button("Run Thinking Agent"):
    with st.spinner("Running insights..."):
        try:
            response = requests.get(f"{BASE_URL}/think")
            if response.status_code == 200:
                insights = response.json()
                natural_text = render_insights_natural(insights)
                st.text_area("Insights (Natural Language)", natural_text, height=400)
            else:
                st.error("Failed to run thinking agent.")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")
