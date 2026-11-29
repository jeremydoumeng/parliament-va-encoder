# Debate Heat · Measuring Emotion in Parliamentary Speech Without a Single Label (project page)

Project page for our Hi!ckathon (Hi! PARIS 2026, Team 19) submission: a weakly supervised valence/arousal model for French, British and US parliamentary speeches, and Debate Heat, a thermometer for parliamentary debate.

- `index.html`: the page (plain HTML/CSS, no build step).
- `papers/`: the scientific paper (2 p.) and the white paper (1 p.), linked from the page.
- `static/images/`: figures rendered from the paper PDFs (version v4), app screenshot, paper thumbnails.
- `debate-heat/`: the Debate Heat web app (live demo), linked from the page.
- Code: https://github.com/jeremydoumeng/parliament-va-encoder

## Preview locally

```bash
python3 -m http.server 8000     # then open http://localhost:8000
```

## Publish

Settings → Pages → Source: "Deploy from a branch", branch `gh-pages`, folder `/ (root)`.
Note: on GitHub Free/Pro/Team, a Pages site is publicly visible even when the repository is private.

## Update the papers

Replace `papers/scientific.pdf` and `papers/white.pdf`. If figures change, re-render them to PNG (on macOS: `qlmanage -t -s 2400 -o /tmp/out fig.pdf`, then copy `fig.pdf.png` to `static/images/fig.png`).
