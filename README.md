# Property Match Recommender

[![tests](https://github.com/mohamed-oda245/realestate-reco/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamed-oda245/realestate-reco/actions/workflows/tests.yml)

A buyer states a budget, an area and a number of bedrooms, and gets back the listings that fit, ranked, with a reason for every position. When nothing fits, it says so instead of showing the closest thing and calling it a match.

1. **Requirements Before Ranking** → budget, area, bedrooms, type, must-haves and delivery are conditions, so a listing that fails one never appears as a match.
2. **A Reason per Match** → up to three lines read off the fit terms that were actually scored, so the order can be explained to the buyer instead of defended.
3. **The Closest Misses** → when nothing clears the requirements it names the two nearest listings and what each one misses on, so the ask can be adjusted.
4. **Scores Without Python** → the trained weights export to a bundle a browser can score with, so the same ranking can run inside a chat page.

## What the tests show

- **38 checks** with `python3 -m tests.test_all`, 8 of them comparing the hand-derived gradients against finite differences, so the training code is verified rather than assumed.
- **Top-3 hit rate 0.50 and MRR 0.333** on 6 buyer profiles held out entirely, with the 40 listings they are ranked against kept out of every training pair. On the training profiles the same measures are 1.00 and 0.702.
- **Where those numbers come from, and their limit:** the labels are 630 hand-ranked pairwise judgements over 20 invented buyer profiles, not click data. Six test profiles is a small sample, and the catalogue is generated, not scraped.

```
python3 -m reco.train          # trains the towers, writes data/towers.npz and data/metrics.json
python3 -m reco.server         # demo page on http://127.0.0.1:8000 (PORT=8124 to change)
python3 -m reco.export         # writes data/bundle.json + data/reference.json for the JS port
python3 -m tests.test_all      # 38 checks
```

## What it ranks

A catalogue of 240 listings, every one invented: neighbourhood, type, bedrooms, bathrooms, size, price, finishing, delivery date and features. `reco/catalogue.py` generates them from a fixed seed. The price bands and size ranges in that generator are arbitrary demo values. They are not market data and nothing here says what anything costs in Cairo.

## The model

Two small MLPs, 3,200 parameters in total:

- a **user tower** turns a buyer's criteria (budget, bedrooms, minimum size, areas, type, must-haves, finishing floor, delivery ceiling) into a 16-dimensional vector;
- an **item tower** turns a listing's attributes into a 16-dimensional vector;
- both outputs are L2-normalised and the score is their dot product.

Trained with a Bayesian personalisation (BPR) pairwise loss on "this listing is better than that one for these criteria", Adam, 800 epochs, about 2 seconds on one CPU core. The analytic gradients are checked against finite differences in the tests (8 of the 38 checks), so the training code is verified, not assumed.

## Where the training labels come from, and what the numbers mean

No public dataset of buyer interactions over Egyptian listings exists, so the labels are mine. For 20 buyer profiles (a realistic mix: "3 beds in New Cairo, 4M, parking, ready", "villa, 5 beds, garden, Sheikh Zayed, 12M", "studio under 1.2M", and one impossible ask), I read ten candidate listings against the stated ask and ranked all ten by hand. That is 45 pairwise preferences per profile, **630 training constraints** from the 14 training profiles. The rankings are in `reco/labels.py` with the rule I applied: budget and area first, then the stated must-haves, then type, size, finishing and delivery.

- **Test set:** 6 profiles held out entirely, and their ten candidates are drawn from **40 listings that never appear in any training pair**, so the numbers measure generalisation to listings and asks the model has not seen.
- **Result:** top-3 hit rate **0.50** (my #1 pick lands in the model's top 3 half the time) and MRR **0.333** on those 6 profiles. On the training profiles the same measures are 1.00 and 0.702.
- **Hyperparameters** (hidden size, embedding size, weight decay, learning rate, epochs) were chosen by a grid of 48 configurations scored on a **validation split of four training profiles** (`p03`, `p06`, `p10`, `p13`), never on the test profiles. `python3 -m tools.tune` reproduces that search.
- **Honest read:** six test profiles is a small, noisy sample. Half of them order my top pick into the model's top three; the model is not a substitute for an agent's judgement, and the ranking is only as good as the 630 judgements behind it. Treat this as a working pipeline with a measured, modest result, not as a claim about a real buyer population.

## How a request is answered

1. **Filter.** Budget, area, bedrooms (plus or minus one), type, must-haves and delivery are treated as requirements: a listing that fails one is not shown as a match.
2. **Order.** The towers score what is left and the list comes back ranked.
3. **Explain.** Each match carries up to three reason lines, read off the fit terms the model scores (budget, bedrooms, area, size, type, must-haves, and what is missing). They are computed from the listing and the criteria, not generated text.
4. **Nothing fits.** If no listing clears the requirements, the answer says so and shows the two closest misses with what each one misses on ("8.6x the 0.30M budget", "in Rehab, asked for Zamalek"), so the criteria can be adjusted instead of the buyer being shown a fake match.

## What is stubbed

- **The labels are my judgements, not click data.** There is no interaction log behind this and the README does not pretend there is.
- **The catalogue is generated, not scraped.** No client data, no real listings, no live inventory, no images, no addresses beyond the neighbourhood name.
- **No text understanding yet.** Criteria arrive structured. Turning a WhatsApp message into those criteria is the lane's job (the lane intent model names the intent; slot extraction for budget, area and bedrooms is not in this repo).
- **Not wired into the live lane demo yet.** `data/bundle.json` carries the encoded listing matrix, both towers and the feature spec so a JavaScript client can score listings without Python, and `data/reference.json` holds three criteria with Python's user vectors and top ids for the JS port to be tested against. The lane page itself still shows its own seven fixed listings.

## Layout

```
reco/catalogue.py   240 generated listings from a fixed seed
reco/features.py    the two encoders and the interpretable fit terms
reco/towers.py      the towers, BPR loss, and analytic gradients
reco/labels.py      20 hand-ranked profiles and the constraints they imply
reco/train.py       training, held-out evaluation, writes data/
reco/rank.py        filter, order, explain, nothing-fits
reco/export.py      bundle + reference fixtures for the JS port
reco/server.py      demo page and /api/rank
tools/tune.py       the hyperparameter search
tests/test_all.py   38 checks
```
