# TubeMind chatbot — VS Code setup (Windows)

## 1. Install the tools
- Install Python 3.11 or newer and Visual Studio Code.
- In VS Code, install the Microsoft **Python** extension.

## 2. Open this project
In VS Code choose **File → Open Folder** and select the `TubeMind` folder.

## 3. Create and activate a virtual environment
Open **Terminal → New Terminal** and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, use Command Prompt terminal and run `.venv\Scripts\activate.bat`, then `pip install -r requirements.txt`.

## 4. Add API keys
Copy `.env.example` to `.env`. Put your own keys in `.env`:

```dotenv
MISTRAL_API_KEY=your_mistral_key
GROQ_API_KEY=your_groq_key
```
Get keys from the Mistral and Groq developer dashboards. Keep `.env` private; never share it or commit it to Git.

## Deploying to Render
The backend gets captions through FetchTranscript's hosted API so it does not fetch YouTube directly from Render's blocked cloud IP. Create a free account, copy its API key, then add it as `TRANSCRIPT_API_KEY` in the Render backend Environment settings. Keep the key private. The free tier is limited to 100 calls per month; after it runs out, the app reports that the monthly credits are used up.

The Render blueprint creates two services: `tubemind` (FastAPI backend) and `tubemind-frontend` (static frontend). Set `API_BASE_URL` on the frontend to the backend's public URL, such as `https://tubemind.onrender.com`. Set `FRONTEND_ORIGINS` on the backend to the frontend's public URL, such as `https://tubemind-frontend.onrender.com` (no trailing slash). The frontend build embeds the backend URL, and FastAPI CORS allows requests from the configured frontend origin. Set both URLs after the first deploy if Render assigns different names/URLs, then redeploy both services.

## 5. Select Python in VS Code
Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

## 6. Run the chatbot
In the VS Code terminal:

```powershell
python -m uvicorn app:app --reload
```
Open **http://127.0.0.1:8000** in your browser. Paste a YouTube URL or video ID, enter a question, and choose **Ask about this video**. Keep the terminal open while using it; press `Ctrl+C` to stop the server.

## Troubleshooting
- `ModuleNotFoundError`: activate `.venv` and rerun `pip install -r requirements.txt`.
- API key error: check `.env` spelling, values and that the file is beside `app.py`.
- No captions: choose a video with captions in Hindi, English, French or Spanish.
- YouTube blocked requests on Render: configure `TRANSCRIPT_PROXY_URL` as described above and redeploy.
