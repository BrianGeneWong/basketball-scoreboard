# Basketball Scoreboard

A single-page basketball scoreboard: editable team names, scores, fouls, timeouts, and a 24/14 shot clock. No build step, works offline once loaded, and state survives a page refresh (localStorage).

## Controls
- **+1**: adds a point and resets the shot clock to 24
- **Undo point (−1)**: fixes a mistaken point
- **24 / 14**: resets the shot clock (keeps running if it was running)
- **Start / Stop**: runs the shot clock; buzzes at 0
- **Fouls / Timeouts**: +/− per team; "Bonus" lights at 5 team fouls
- Click a team name to rename it
- Keyboard: Space = start/stop, Q = +1 home, P = +1 away

## Deploy to GitHub Pages
Push this repo to GitHub, then go to Settings → Pages → Source: "Deploy from a branch" → `main` / `/ (root)`.
