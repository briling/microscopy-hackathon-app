# Lamina: interactive app demo

A self-contained front-end prototype for the basement membrane app. It replays a
real run of our pipeline on example image `Os80_IIb_44` with precomputed results
(final U-Net mask and tracked thickness profiles).

## Open it

Open `index.html` in a browser, or serve the folder:

```bash
cd demo
python -m http.server 8000   # then open http://localhost:8000
```

## Files

- `index.html`: the page (HTML, CSS and JS, no dependencies). The thickness
  profiles for image 44 (409 points, histogram, statistics) are embedded as JSON.
- `raw44.jpg`: the raw TEM image at full resolution (2048 px), so zooming stays sharp.
- `mask44.png`: the final U-Net mask as a transparent overlay.

## Next step

Connect it to `bmseg` through a small API that streams one event per pipeline
stage, so the diagram lights up on real uploads instead of replaying image 44.
