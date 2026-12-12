# CrewAI Content Studio

A Streamlit app where a crew of 3 AI agents turns source material into a reviewed article and social media captions.

## How it works
1. Researcher: pulls supported facts from the source only
2. Writer: writes an article and 3 social captions
3. Reviewer: checks the draft, flags weak claims, and adds a human review checklist

## Features
- Evidence sources: classroom demo, YouTube video URL, YouTube channel URL, or pasted transcript
- Tabs for every step: reviewed content, research brief, writer draft, original evidence
- Human approval checkbox before the final article can be downloaded
- Works with Groq models through CrewAI

## Run locally
1. python -m venv venv
2. venv\Scripts\activate
3. pip install -r requirements.txt
4. Create a .env file with: GROQ_API_KEY=your_key_here
5. streamlit run crewai_content_studio.py

## Note
AI review does not guarantee that every statement is correct. A human must check the sources before sharing. Educational project only.

## Author
Muhammad Yaseen Botaj
SOLO STUDIO