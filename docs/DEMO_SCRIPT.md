# Demo video script

A silent, captioned walkthrough is already recorded: [`docs/demo_walkthrough.mp4`](demo_walkthrough.mp4). Use the table below to record a narrated version if you want one.

Record with any screen recorder (QuickTime: File > New Screen Recording) at 1440x900, browser zoom 100%.
Open the live dashboard first: https://ipl-analytics-20.streamlit.app/ (let it wake up before recording).

| Time | On screen | Say |
|---|---|---|
| 0:00 | Header chips | "This is IPL Match Intelligence: live win probability for T20 chases, a ball-by-ball replay, and a drift monitor, evaluated on a strictly chronological hold-out." |
| 0:15 | Live tab, click *Last-Over Thriller* | "18 off 6 balls. The model says 33% for the chasing side. The bars are exact Shapley values: how much the target, wickets and pace each push the probability from a par chase." |
| 0:40 | What-if chart | "And a what-if panel: a six moves the win chance by about thirty points, a wicket by twenty." |
| 0:55 | Replay tab, click *KKR v GT 2023*, toggle Auto-play | "Every delivery is scored by win-probability added. These are held-out matches the model never trained on. Watch it collapse to 0.1% and then a last-ball six swings it by 88 points." |
| 1:20 | Next Ball tab, pick V Kohli and JJ Bumrah | "A 7-class next-ball model, optionally by batter and bowler, and 2,000 simulated next overs. The gain over a by-over baseline is small but statistically real: one delivery is mostly luck." |
| 1:40 | Player Impact tab | "Every delivery of every chase is credited to the batter and bowler by win probability added. Default is the held-out 2023+ era, so it is out of sample." |
| 1:55 | Phases tab | "The 2023 scoring jump hit powerplay and middle overs; the death overs barely moved." |
| 2:10 | Model Card tab | "Everything is held out, with bootstrap intervals. 79.9% accuracy vs 79.3% for a 4-variable logistic: a modest gain. I also tested whether player identities improve the live model: they do not, and the card says so." |
| 2:25 | Reliability curve + drift table | "It is well calibrated, ECE 0.013. The 2023 Impact Player rule shifted scoring by 24 runs, which is why the drift monitor flags significant drift." |
| 2:40 | `/docs` page of the API (https://simply-mihir-ipl-analytics-api.hf.space/docs) | "The same models are served by a FastAPI service, tested by CI and a nightly smoke test." |
| 2:50 | End card: GitHub URL | "Code, model card and the lessons I learned, including a calibration gain that turned out to be a leak, are on GitHub." |

Upload to YouTube (unlisted) or Loom, then paste the link into the README "Demo video" line.
