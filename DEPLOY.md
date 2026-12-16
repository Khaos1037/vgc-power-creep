# Publishing the app (Streamlit Community Cloud, free, ~10 minutes)

Files that go in the repo root: app.py, requirements.txt, prompt.txt, teams.csv, pokemon.csv

1. Create a GitHub account (github.com) if you don't have one.
2. New repository -> name it `vgc-power-creep` -> Public -> Create.
3. "uploading an existing file" -> drag in the five files above -> Commit changes.
4. Go to share.streamlit.io -> sign in with GitHub -> Create app -> "Deploy a public app from GitHub".
   - Repository: <you>/vgc-power-creep   Branch: main   Main file path: app.py
   - Optional: pick a custom subdomain, e.g. vgc-power-creep
5. Advanced settings -> Python 3.12 (or 3.13) -> Secrets box (this keeps the key out of GitHub):
       GROQ_API_KEY = "gsk_..."
   (Skip this and the app still works; the AI tab shows a rule-based fallback.)
6. Deploy. First build takes 2-4 minutes. Your URL looks like https://vgc-power-creep.streamlit.app
7. Open it, click through all four tabs, and put the URL on the cover slide and conclusions slide.

# Alternative: Hugging Face Spaces
1. huggingface.co -> New Space -> SDK: Streamlit -> Public.
2. Upload the same five files (Files tab -> Add file). The Space needs a README.md starting with:
       ---
       title: VGC Power Creep
       sdk: streamlit
       app_file: app.py
       ---
3. Settings -> Variables and secrets -> New secret: GROQ_API_KEY.
4. URL: https://huggingface.co/spaces/<you>/<space-name>

# Brightspace upload
video, slide deck (PDF), app.py, requirements.txt, teams.csv, pokemon.csv, prompt.txt, and the app link.

# Getting a free Groq key
console.groq.com -> sign in -> API Keys -> Create API Key (starts with gsk_). Free tier is fine for a demo.

# Notes
- Never paste the API key into app.py or GitHub. Streamlit reads it from Secrets.
- Free Streamlit apps sleep after inactivity; open the URL right before recording so it's awake.
- Run locally first: pip install -r requirements.txt; streamlit run app.py
