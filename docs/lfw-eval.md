# What the service measured on LFW

2026-11-28, `eval/lfw_eval.py`: the 1,000 test pairs of Labeled Faces in the Wild
(funneled, 250 x 250 pictures of public figures) through this repository's own engine
with insightface `buffalo_l` v0.7, method `scrfd-arcface-aligned-v1`. For each picture
the face nearest the centre is taken.

| | |
|---|---|
| pairs scored | 989 of 1,000 (in 11 pairs the detector found no face in one picture) |
| same person (492 pairs), cosine | median 0.692, 5th percentile 0.517, 1st percentile 0.335 |
| different people (497 pairs), cosine | median 0.000, 95th percentile 0.099, 99th 0.143, highest 0.199 |
| best single threshold | 0.23: 99.6% of pairs right |
| at 0.30 | 99.0% of same-person pairs kept, no different pair accepted |
| at 0.40 | 98.4% of same-person pairs kept, no different pair accepted |

So on this set nothing between different people reached 0.2, and 95% of same-person
pairs were above 0.5. That is where the README's bands come from: 0.5 and up is the
same person, 0.3 to 0.5 is worth suggesting.

What this does not tell you: LFW is adults, mostly front-facing, mostly one photograph
session apart. Family libraries have children growing up, profiles, sunglasses and
faces a few dozen pixels wide, and all of those sit lower. Nothing here was measured on
such pictures. Treat 0.3 to 0.5 as a suggestion a person confirms, and measure on your
own approved people before trusting a threshold with no one looking.
