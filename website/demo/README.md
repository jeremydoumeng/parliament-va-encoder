# Debate Heat: sample debate

This folder holds the sample debate played by the Demo tab.

| File | What it is |
|---|---|
| `debat.mp4` | the debate recorded by the team (H.264, 720p, preferably under 50 MB). Not tracked by git: over the 2 MB limit of the working repository. |
| `debat.vtt` | its timed subtitles, with speakers. Make them on the Analyze tab: choose the video, let it transcribe, assign speakers with keys 1 to 9, then download the .vtt. |
| `debate_script.txt` | the script to film: two fictional candidates and a moderator, about 4 minutes, with stage directions. |

Place `debat.mp4` and `debat.vtt` here, then rebuild the site: the folder is copied to `site/demo/` and
the Demo tab plays them at once, without transcription. Without `debat.vtt`, the page plays `debate_script.txt` on a drawn set,
at speaking pace.

`debat_fictif.vtt` is an older French sample, no longer used by the site.
