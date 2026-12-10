# Deploying PaperLens (free)

## 1. Create the GitHub repo
1. https://github.com/new → name `paperlens`, **Public**, no README → **Create repository**.
2. Click **uploading an existing file** and drag in **everything** in this folder:
   `.github`, `eval`, `index`, `paperlens`, `papers`, `static`, `tests`, `.gitignore`, `.python-version`,
   `Dockerfile`, `DEPLOY.md`, `index.py`, `LICENSE`, `pytest.ini`, `README.md`, `requirements.txt`, `requirements-dev.txt`.
   - Make sure `.github` is included (it holds the CI workflows). Windows Explorer shows it; if you can't see
     it, turn on **View → Show → Hidden items**.
3. **Commit changes**.

## 2. Let GitHub Actions build the embedding index
1. Repo → **Settings → Actions → General → Workflow permissions** → choose **Read and write permissions** → Save.
2. Repo → **Actions** tab. If it asks, click **I understand my workflows, go ahead and enable them**.
3. Click **Build search index** → **Run workflow** → **Run workflow**. Takes about 3–5 minutes.
4. When it's green, a new commit "Rebuild search index" appears and `index/embeddings.npy` exists.
5. The **CI** workflow also runs; open a run and scroll to the summary to see the evaluation scores.
   Put the "Hybrid + rerank" numbers into the table in README.md.

(The repo already contains a keyword-only index, so the site works even before this step.)

## 3. Deploy on Vercel
1. https://vercel.com → **Add New… → Project** → import `paperlens`.
2. Project name `paperlens` (if taken, Vercel suggests another; that's fine).
3. **Environment Variables**: `GROQ_API_KEY` (and `GEMINI_API_KEY` if you have it).
4. **Deploy**. Then open:
   - `https://<your-project>.vercel.app` → the web page; ask one of the example questions
   - `https://<your-project>.vercel.app/health` → `stages` should show `"dense": true, "rerank": true`
5. If your address isn't `paperlens.vercel.app`, update it in README.md and in the portfolio
   (`site/index.html` "Live demo" link and `space/knowledge/03_projects.md`).

## 4. Update the portfolio
Upload the two updated portfolio files:
- `site/index.html` → your `Waheediqbal-developer.github.io` repo
- `space/knowledge/03_projects.md` → `knowledge/` in your `ask-waheed` repo (and `eval/cases.jsonl` to `eval/`)
