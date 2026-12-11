# Deployment Guide

This deploys the project for **free**:

- **Backend (FastAPI)** → Hugging Face Spaces (Docker)
- **Frontend (Next.js)** → Vercel

Architecture in production:

```
Browser ──▶ Vercel (Next.js)  ──POST /chat (SSE)──▶  HF Space (FastAPI + FAISS + fastembed)
                                                          └──▶ Groq API (LLM, gpt-oss-20b)
```

Deploy in this order: **backend first** (so you have its URL for the frontend),
**frontend second**, then **point CORS back at the frontend**.

---

## 1. Backend → Hugging Face Space (Docker)

A Space is its own git repo. Because our backend lives in a subfolder of the
main repo, we create a Space and push the **contents of `backend/`** into it.

### 1a. Create the Space
1. Go to https://huggingface.co/new-space
2. Name it e.g. `center-desk-rag-api`.
3. **Space SDK:** choose **Docker** → **Blank**.
4. Visibility: Public (free). Create the Space.

### 1b. Log in to Hugging Face for git (once per machine)
Hugging Face no longer accepts account passwords for git
([announcement](https://huggingface.co/blog/password-git-deprecation)). Use an
**access token** with **Write** permission instead
(https://huggingface.co/settings/tokens), and save it in git's credential
store once so later pushes need no prompt:

```bash
hf auth login --add-to-git-credential
# paste the token when prompted
```

If the `hf` command isn't available (older `huggingface_hub`), use
`python -m huggingface_hub.commands.huggingface_cli login --add-to-git-credential`.

Run this in a normal terminal, since it reads the token without showing it.
Alternatively, add an SSH key at https://huggingface.co/settings/keys and use
`git@hf.co:spaces/<your-username>/center-desk-rag-api` as the remote.

> Don't put the token in the remote URL (`https://user:token@...`): it would be
> stored in plain text in `.git/config`.

### 1c. Push the backend code into the Space
From a terminal, in a folder **outside** this project (so the two git repos
don't collide):

```bash
# Clone the empty Space repo (use the URL shown on your Space page)
git clone https://huggingface.co/spaces/<your-username>/center-desk-rag-api
cd center-desk-rag-api

# Copy the backend contents in. Do NOT copy .env, .venv, vector_store, eval, or
# scripts. From this Space folder, with <PROJECT> = path to this project:
cp -r "<PROJECT>/backend/app" .
cp -r "<PROJECT>/backend/data" .
cp "<PROJECT>/backend/Dockerfile" .
cp "<PROJECT>/backend/.dockerignore" .
cp "<PROJECT>/backend/requirements.txt" .

# Use the Space metadata file as the Space's README.md (it has the YAML
# frontmatter HF needs: sdk: docker, app_port: 7860)
cp "<PROJECT>/backend/deploy/hf_space_README.md" README.md

git add -A
git commit -m "Deploy Center Desk RAG API"
git push
```

### 1d. Set the Space secrets
On the Space page → **Settings** → **Variables and secrets**:
- `GROQ_API_KEY` — **secret** — your Groq API key (the LLM uses it; free at
  https://console.groq.com/keys).
- `LLM_MODEL` — **variable**, optional — overrides the default
  `openai/gpt-oss-20b` (see *Changing the LLM model* below).
- `CORS_ORIGINS` — **variable** — leave as a placeholder for now (e.g.
  `http://localhost:3000`); you'll set the real Vercel URL in step 3.

The Space will build the Docker image (installs deps, downloads the embedding
model, builds the FAISS index) and start. First build takes a few minutes.

### 1e. Verify
Your API base URL is `https://<your-username>-center-desk-rag-api.hf.space`.
Open `…/health` in a browser. It should return
`{"status":"ok","indexed_entries":220,"model":"openai/gpt-oss-20b"}`.

Then send a test question:

```bash
curl -N -X POST https://<your-username>-center-desk-rag-api.hf.space/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"A resident is locked out of their room, what should I do?"}'
```

---

## 2. Frontend → Vercel

1. Go to https://vercel.com → **Add New… → Project** → import this GitHub repo.
2. **Root Directory:** set to `frontend` (click *Edit* and pick the folder).
   Vercel auto-detects Next.js.
3. **Environment Variables:** add
   - `NEXT_PUBLIC_API_URL` = your Space URL from step 1e
     (e.g. `https://<your-username>-center-desk-rag-api.hf.space`)
4. **Deploy.** Vercel builds and gives you a URL like
   `https://center-desk-assistant-rag.vercel.app`.

> `NEXT_PUBLIC_*` variables are baked in at **build time**. If you change the URL
> later, trigger a redeploy (Deployments → ⋯ → Redeploy).

---

## 3. Connect CORS (backend ⇄ frontend)

Back on the **Space** → Settings → Variables and secrets, set:
- `CORS_ORIGINS` = your Vercel URL (e.g. `https://center-desk-assistant-rag.vercel.app`)

Save — the Space restarts. (Comma-separate if you want to keep localhost too,
e.g. `https://…vercel.app,http://localhost:3000`.)

Now open your Vercel URL and ask a question — it should stream a grounded answer.

---

## Notes & gotchas
- **Cold starts:** free HF Spaces sleep after inactivity; the first request after
  idle takes a few seconds to wake.
- **Why CORS matters here:** the backend calls the Groq API with *your*
  key, so restricting origins stops other websites from spending your quota
  through your API. Keep `CORS_ORIGINS` limited to your own frontend.
- **Local dev still works** unchanged: backend on `:8000`, frontend on `:3000`
  with `frontend/.env.local` pointing at `http://localhost:8000`.
- **Groq free tier:** requests are rate-limited. Normal chat use stays well under
  the limits; a fast `eval.run_eval --judge` run can hit them (the harness retries
  once per item).

---

## Updating the deployment

**Frontend:** push to GitHub; Vercel redeploys automatically.

**Backend:** the Space does not track GitHub, so copy the new code into your
existing Space clone and push. From the Space folder, after updating `main` in
this project:

```bash
rm -rf app data            # drop old copies so deleted files don't linger
cp -r "<PROJECT>/backend/app" "<PROJECT>/backend/data" .
rm -rf app/__pycache__     # never commit bytecode
cp "<PROJECT>/backend/Dockerfile" "<PROJECT>/backend/.dockerignore" "<PROJECT>/backend/requirements.txt" .
cp "<PROJECT>/backend/deploy/hf_space_README.md" README.md

git add -A
git status                 # check only expected files changed
git commit -m "Update backend"
git push
```

The Space rebuilds automatically (a few minutes). Re-run the checks in step 1e.

## Changing the LLM model

The LLM is configured by environment variables, so switching model or provider
needs no code change:

- `LLM_MODEL`: the model id (default `openai/gpt-oss-20b`).
- `LLM_BASE_URL`: any OpenAI-compatible endpoint (default
  `https://api.groq.com/openai/v1`).
- `GROQ_API_KEY` / `LLM_API_KEY`: the key for that endpoint.

Providers retire models. If `/chat` fails with *404 model does not exist*, list
the models your key can use and set `LLM_MODEL` on the Space (Settings →
Variables and secrets; the Space restarts, no rebuild):

```bash
curl -s https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"
```
