# Andaaz Se — Winter Recipe Reconstructor

Built for the AWS Winter Hacks hackathon.

**Live demo:** `<ADD YOUR DEPLOYED URL HERE>`

## The problem

Winter and festive cooking (gajar ka halwa, sarson ka saag, plum cake...) is full of YouTube videos where the
recipe is incomplete:

- Amounts are vague ("thoda sa ghee", "andaaze se") or never mentioned. Many Shorts have only background music.
- Recipes serve 2-4 people, but festive gatherings need 10-20, and simply multiplying everything by 5 ruins the
  salt, spices and ghee.
- Some steps are only *shown*, so you keep rewinding.

## What it does

Paste a YouTube / Shorts link, or upload a video, and get:

1. **A reconstructed recipe**: ingredients and steps, even when nobody speaks in the video.
2. **Honest quantities.** Every amount is labelled:
   - *stated in video*
   - *estimated from visuals* (with a likely range and the visual cue used)
   - *typical amount, not seen in video* (low confidence)
   - *not shown*
3. **Jump-to-moment links** on every ingredient and step, plus evidence snapshots for uploaded videos.
4. **A scaling engine** (plain code, not the LLM): bulk ingredients scale linearly, salt/spices and pan-coating
   fat scale sub-linearly, with batch and timing notes. The page shows naive multiplication vs. smart scaling
   side by side. The scaling exponents are heuristics, not science.
5. An editable "original recipe serves N" field, because silent videos never say how many it serves.

## How it works

```
Browser (mobile or desktop)  ->  FastAPI server  ->  Gemini (multimodal)
                                   |  - YouTube link: transcript (if available) + video URL
                                   |  - Upload: OpenCV samples up to 30 frames
                                   |  - Output is validated and normalized in code
                                   '- Scaling runs in the browser in plain JavaScript
```

## Built on AWS

`<UPDATE THIS SECTION WITH WHAT YOU ACTUALLY USED, e.g.:>`
- Amazon EC2 runs the FastAPI app (public URL above)

## Run locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here        # Windows PowerShell: $env:GEMINI_API_KEY="your_key_here"
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (not the HTML file directly). From a phone on the same Wi-Fi, use
`http://<your-laptop-ip>:8000`.

## Safety notes

- All model output is HTML-escaped before display.
- Uploads are limited to video file types and 100 MB.
- The prompt tells the model to treat transcripts and on-screen text as data, not instructions.
  This reduces prompt-injection risk but cannot eliminate it.

## Known limitations

- Quantity estimates from video are approximate. That is why every one is labelled with its basis and confidence.
- Evidence snapshots are only produced for uploaded videos. YouTube links get timestamps but no images.
- Transcripts may be unavailable from cloud servers, in which case the app relies on the model viewing the video.
- No accounts, caching or rate limiting yet.