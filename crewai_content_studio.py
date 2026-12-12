import os
import re
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi

load_dotenv()
st.set_page_config(page_title="SOLO STUDIO | CrewAI Content Studio", page_icon="🎬", layout="wide")

DEMO_EVIDENCE = """
SOURCE: Fictional Aicademy 360 classroom workshop (SYNTHETIC TRAINING EXAMPLE)
TOPIC: Building a useful AI research agent
NOT A REAL YOUTUBE VIDEO. DO NOT PRESENT THIS AS VERIFIED NEWS.

Workshop notes:
00:00 An AI agent receives a goal and may use tools to complete a task.
00:32 A normal chatbot generates responses; a tool-using agent can search or take permitted actions.
01:10 A tool call should return an observation that the agent can inspect.
01:48 A practical research workflow collects evidence, drafts a summary, and checks its sources.
02:30 Giving an agent more tools does not automatically make it reliable.
03:06 Human approval is recommended before publishing or performing consequential actions.
03:42 A company might use a research agent to prepare first drafts of internal reports.
04:25 Success should be measured using correctness, time saved, cost and review effort.
""".strip()


def video_id_from_url(url):
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        raise ValueError("Use a valid public YouTube watch or youtu.be URL.")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    elif parsed.path.startswith("/shorts/"):
        video_id = parsed.path.split("/")[2]
    else:
        raise ValueError("Use a video watch link or YouTube Shorts link.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("The YouTube video ID is invalid.")
    return video_id


def get_video_evidence(video_url):
    video_id = video_id_from_url(video_url)
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en", "ur"])
        lines = [f"[{int(piece.start // 60):02d}:{int(piece.start % 60):02d}] {piece.text}" for piece in fetched]
        text = "\n".join(lines).strip()
    except Exception as error:
        raise ValueError(
            "YouTube captions could not be retrieved over HTTPS. This can happen due to "
            "network/SSL restrictions, YouTube blocking requests, or unavailable captions. "
            "Use the optional backup transcript field or select Paste transcript. "
            f"Technical detail: {type(error).__name__}"
        ) from error
    if not text:
        raise ValueError("This video has no readable transcript. Use the backup transcript or Paste transcript option.")
    return {
        "title": f"YouTube video {video_id}",
        "source": f"https://www.youtube.com/watch?v={video_id}",
        "creator": "Not fetched (captions-only mode)",
        "evidence": text[:30000],
        "kind": "YouTube transcript (captions only)",
    }


def get_channel_evidence(channel_url, topic):
    parsed = urlparse(channel_url.strip())
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in ("youtube.com", "www.youtube.com"):
        raise ValueError("Enter a public YouTube channel URL.")
    channel_path = parsed.path.rstrip("/")
    if channel_path.endswith("/videos"):
        channel_path = channel_path[:-7]
    if not (channel_path.startswith("/@") or channel_path.startswith("/channel/")):
        raise ValueError("Use a channel /@handle or /channel/UC... URL.")
    with YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "playlistend": 30}) as ydl:
        playlist = ydl.extract_info(f"https://www.youtube.com{channel_path}/videos", download=False)
    entries = list(playlist.get("entries") or [])
    terms = set(re.findall(r"[a-z0-9]{3,}", topic.lower()))
    ranked = sorted(entries, key=lambda e: len(terms & set(re.findall(r"[a-z0-9]{3,}", (e.get("title") or "").lower()))), reverse=True)
    valid = [e for e in ranked if len(terms & set(re.findall(r"[a-z0-9]{3,}", (e.get("title") or "").lower()))) > 0]
    if not valid:
        raise ValueError("No clearly matching title found in the channel's recent videos. Paste a direct video URL instead.")
    video_id = valid[0].get("id")
    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Could not identify the selected video ID.")
    result = get_video_evidence(f"https://www.youtube.com/watch?v={video_id}")
    result["kind"] = "Channel match + YouTube transcript"
    return result


def run_content_crew(topic, audience, tone, source_data, model_name):
    llm = LLM(model=f"groq/{model_name}", temperature=0.2, max_tokens=1700)
    researcher = Agent(
        role="Evidence Researcher",
        goal="Extract relevant, verifiable points about {topic} from the supplied source only.",
        backstory="You are careful about factual accuracy, source attribution and uncertainty.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=2,
    )
    writer = Agent(
        role="Educational Content Writer",
        goal="Turn source-backed research into a clear blog and social media post for {audience}.",
        backstory="You specialize in accessible, interesting writing without inventing facts.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=2,
    )
    reviewer = Agent(
        role="Accuracy and Quality Reviewer",
        goal="Check drafted content against evidence, flag unsupported claims and create a publish-ready revised version.",
        backstory="You are a skeptical editor who values citations, limitations and human review.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=2,
    )
    research_task = Task(
        description=(
            "Research the topic {topic} using ONLY the source below. Do not browse the web or invent facts. "
            "Quote only short supporting snippets and preserve timestamps if they exist. "
            "If information is not stated, say 'Not supported by provided source'. "
            "SOURCE TITLE: {source_title}\nSOURCE LINK/LABEL: {source_link}\nSOURCE TEXT:\n{source_evidence}"
        ),
        expected_output="A research brief: 5-7 supported facts, source references and a list of uncertainties.",
        agent=researcher,
    )
    writing_task = Task(
        description=(
            "Using the research brief, write a 350-500 word Markdown article on {topic} for {audience}. "
            "Tone: {tone}. Include a hook, three clear sections, practical takeaways and source attribution. "
            "Then provide three short LinkedIn/social captions. Never make up quotes, statistics or citations."
        ),
        expected_output="A Markdown article followed by a section titled 'Social Media Captions'.",
        agent=writer, context=[research_task],
    )
    review_task = Task(
        description=(
            "Review the draft against the research brief and source material. Remove unsupported statements. "
            "Return an improved Markdown article and three captions. Add 'Sources' with the supplied source title and link/label. "
            "Add a short 'Human Review Checklist' and explicitly identify important remaining uncertainties. "
            "Do not claim independent external verification."
        ),
        expected_output="Final reviewed Markdown article, three captions, source attribution and human checklist.",
        agent=reviewer, context=[research_task, writing_task],
    )
    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, writing_task, review_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
        planning=False,
        cache=False,
        max_rpm=10,
        share_crew=False,
    )
    inputs = {
        "topic": topic,
        "audience": audience,
        "tone": tone,
        "source_title": source_data["title"],
        "source_link": source_data["source"],
        "source_evidence": source_data["evidence"],
    }
    output = crew.kickoff(inputs=inputs)
    task_outputs = list(getattr(output, "tasks_output", []) or [])
    brief = str(task_outputs[0]) if len(task_outputs) > 0 else ""
    draft = str(task_outputs[1]) if len(task_outputs) > 1 else ""
    review = str(task_outputs[2]) if len(task_outputs) > 2 else str(output)
    return {"research": brief, "draft": draft, "final": review}


st.title("🎬 CrewAI Content Studio")
st.caption("SOLO STUDIO | From a single agent to a real three-agent content workflow")
st.info("Source content → Researcher → Writer → Quality Reviewer → Human approval")

with st.sidebar:
    st.header("Mission Control")
    user_key = st.text_input("Groq API key (optional)", type="password", placeholder="Leave empty to use the app's key")
    api_key = user_key or os.getenv("GROQ_API_KEY", "")
    model_name = st.selectbox("LLM", ["openai/gpt-oss-20b", "llama-3.3-70b-versatile"], index=0)
    st.caption("CrewAI calls Groq. A valid API key and internet connection are required for a real run.")
    if st.button("Clear current results", use_container_width=True):
        st.session_state.pop("crew_output", None)
        st.session_state.pop("crew_source", None)
        st.rerun()

topic = st.text_input("What topic should our crew work on?", "Building useful AI agents")
col_a, col_b = st.columns(2)
with col_a:
    audience = st.selectbox("Audience", ["School students", "Beginners learning AI", "Small business owners", "Tech professionals"])
with col_b:
    tone = st.selectbox("Writing tone", ["Easy and motivating", "Professional and informative", "Friendly and conversational"])

source_mode = st.radio("Choose the evidence source", ["Classroom demo", "YouTube video URL", "YouTube channel URL", "Paste transcript"], horizontal=True)
video_url = ""
channel_url = ""
manual_transcript = ""
video_backup = ""
source_title = ""
if source_mode == "YouTube video URL":
    video_url = st.text_input("Public YouTube video link", placeholder="https://www.youtube.com/watch?v=...")
    video_backup = st.text_area(
        "Backup: paste the video's transcript here (optional, recommended for live classes)",
        height=110,
        placeholder="If YouTube blocks automated captions, the crew can use this text instead. At least 100 characters.",
    )
    st.caption("If YouTube fails, the app can use your pasted backup. It will label the evidence as user-supplied, not verified YouTube captions.")
elif source_mode == "YouTube channel URL":
    channel_url = st.text_input("Public YouTube channel link", placeholder="https://www.youtube.com/@channelname/videos")
    st.caption("Searches up to 30 recent video titles for your topic, then fetches the best match's available transcript.")
elif source_mode == "Paste transcript":
    source_title = st.text_input("Transcript title", "My educational video notes")
    manual_transcript = st.text_area("Paste transcript or video notes", height=160, placeholder="Paste factual source content here...")

if st.button("🚀 Run Three-Agent Crew", type="primary", use_container_width=True):
    if not api_key:
        st.error("Add your GROQ_API_KEY in the sidebar or .env before running.")
    elif not topic.strip():
        st.error("Enter a topic for the project.")
    else:
        try:
            os.environ["GROQ_API_KEY"] = api_key
            with st.status("Preparing evidence and running three agents...", expanded=True) as status:
                st.write("1. Gathering the source evidence")
                if source_mode == "Classroom demo":
                    source_data = {
                        "title": "Fictional classroom workshop: AI research agents",
                        "source": "Synthetic educational demonstration (no external URL)",
                        "creator": "SOLO STUDIO demo",
                        "evidence": DEMO_EVIDENCE,
                        "kind": "Synthetic classroom example",
                    }
                elif source_mode == "YouTube video URL":
                    try:
                        source_data = get_video_evidence(video_url)
                        st.write("YouTube captions were retrieved successfully")
                    except ValueError as youtube_error:
                        if len(video_backup.strip()) < 100:
                            raise ValueError(
                                f"{youtube_error} For a reliable class demo, paste at least 100 characters "
                                "into the backup transcript field and run again."
                            ) from youtube_error
                        video_id = video_id_from_url(video_url)
                        st.warning("Automated YouTube retrieval failed. Continuing with the user-pasted backup transcript, not downloaded captions.")
                        source_data = {
                            "title": f"User-provided transcript for YouTube video {video_id}",
                            "source": f"https://www.youtube.com/watch?v={video_id}",
                            "creator": "User supplied",
                            "evidence": video_backup.strip()[:30000],
                            "kind": "User-pasted transcript backup (not independently verified)",
                        }
                elif source_mode == "YouTube channel URL":
                    source_data = get_channel_evidence(channel_url, topic)
                else:
                    if len(manual_transcript.strip()) < 100:
                        raise ValueError("Paste at least 100 characters of real source notes or transcript.")
                    source_data = {
                        "title": source_title.strip() or "User-supplied notes",
                        "source": "User-supplied text, not independently verified",
                        "creator": "User supplied",
                        "evidence": manual_transcript.strip()[:30000],
                        "kind": "Pasted text",
                    }
                st.write("Starting the sequential crew: Researcher → Writer → Reviewer")
                output = run_content_crew(topic, audience, tone, source_data, model_name)
                st.write("Research, writing, and review tasks returned outputs")
                st.session_state.crew_output = output
                st.session_state.crew_source = source_data
                status.update(label="All three agent tasks completed", state="complete")
        except Exception as error:
            st.error(f"Project could not finish: {error}")
            st.info("If YouTube blocks access or captions are disabled, choose Paste transcript. Check your Groq API key and quotas if crew execution fails.")

if "crew_output" in st.session_state:
    result = st.session_state.crew_output
    source = st.session_state.crew_source
    st.divider()
    st.subheader("Mission Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Specialist agents", "3")
    m2.metric("Tasks completed", "3")
    m3.metric("Source type", source["kind"])
    tab_final, tab_research, tab_draft, tab_source = st.tabs(["✅ Reviewed Content", "🔎 Research Brief", "✍️ Writer Draft", "📚 Original Evidence"])
    with tab_final:
        st.markdown(result["final"])
        approved = st.checkbox("I reviewed the sources and approve this draft for sharing")
        st.download_button("Download final content (.md)", result["final"], "crewai_reviewed_content.md", "text/markdown", disabled=not approved)
        st.caption("Review is mandatory. AI-based review does not guarantee factual correctness.")
    with tab_research:
        st.markdown(result["research"])
        st.download_button("Download research brief", result["research"], "research_brief.md", "text/markdown")
    with tab_draft:
        st.markdown(result["draft"])
    with tab_source:
        st.write("Source title:", source["title"])
        st.write("Source URL / label:", source["source"])
        st.text_area("Input evidence sent to the agents", source["evidence"], height=250)
else:
    st.caption("Run the crew to see the three separate agent outputs, evidence and final reviewed article.")

with st.expander("How this crew works"):
    st.markdown("**Researcher:** reads supplied source and writes facts.  **Writer:** turns the brief into a useful article.  **Reviewer:** checks the draft and produces a revised version.  **You:** verify and approve before sharing.")
    st.markdown("Live YouTube access and transcripts can fail because of network, regional or platform restrictions. Synthetic demo data is labeled and should never be described as actual footage.")
