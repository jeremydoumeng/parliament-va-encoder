# Emotion in Parliament without Labels · Debate Heat (project page draft)

Test draft of the project page for our Hi!ckathon #7 (Hi! PARIS 2026) submission: a weakly supervised valence/arousal model for French, British and US parliamentary speeches, and Debate Heat, a thermometer for parliamentary debate.

- `index.html`: the page (plain HTML/CSS, no build step).
- `papers/`: the scientific paper (2 p.) and the white paper (1 p.), linked from the page.
- `static/images/`: figures rendered from the paper PDFs (version v3), app screenshot, paper thumbnails.
- Code: https://github.com/jeremydoumeng/parliament-va-encoder

## Preview locally

```bash
python3 -m http.server 8000     # then open http://localhost:8000
```

## Publish

Settings → Pages → Source: "Deploy from a branch", branch `main`, folder `/ (root)`.
Note: on GitHub Free/Pro/Team, a Pages site is publicly visible even when the repository is private.

## Update the papers

Replace `papers/scientific.pdf` and `papers/white.pdf`. If figures change, re-render them to PNG (on macOS: `sips -s format png -Z 2400 fig.pdf --out static/images/fig.png`).
