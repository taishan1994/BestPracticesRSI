# R35 measured regression: rejected

Exact freeze/scoring hash 251984cd8c7dadabe8ddf5ccec7092650339f0524d00615f04241c3ee6c99362. Parent R34 70874ae... canonical PASS.

R35 four-row warp keeps each query's own private m/denom and eight-lane subgroup computing all 64/128 channels qK for every actual selected physical key before softmax. Each row separate output V-D dimensions independently normalized from the corresponding selected physical key. Union selected + last64 causal keys overlap once, original partial causal means/top8 ranking unchanged and future keys cannot enter denom. No partial D mixing across keys or V channels used. All five common public reference differentials (S1,S65,S127,S129D128,S513) zero invalid, R4_SMOKE_PASS; D128 maxerr 0.001953125 under unchanged permissive public tolerance.

Original native driver, physical GPU7 only, seed2026, ten warmups,15 timed CUDA event trials median, every timed call L2 flushed by128MiB. All fixed six current public shapes, time of full-routine includes selector/mean/attention, no phase shortcut. Actual full-shape median sequences:
R34 first=[0.873536,1.851264,2.100032,3.271680,0.701824,1.290048], geometry=1.4692532614240317 ms.
R35 child=[0.842112,1.831232,2.596416,4.725312,0.670816,1.259520], geometry=1.5871613479137423 ms.
R34 last=[0.874528,1.847456,2.097408,3.268384,0.704448,1.296224], geometry=1.4705579259763684 ms.

Arithmetic control geometry mean=(1.4692532614240317+1.4705579259763684)/2=1.4699055937002001 ms. Child relative ratio about 8.0 percent slower overall via 1.5871613479137423/1.4699055937002001=1.07977. Most severe public-shape2 goes from ~2.097 to 2.596ms, shape3 D128 goes ~3.268 to 4.725ms; any tiny other-shape benefit cannot offset whole-six-shape increase. Raw clocks CSV preserved with idle/ramp, selected high-clock medians 2422MHz, not claiming locked always-2400; timestamps in some raw driver lines look nonstandard but median raw ms are legible and went to all6.

CONCLUSION: public-reference compatible but slower full-native total so not_promoted. canonical not_run (NOT FAIL), no full canonical PASS from R34 transfers to generated child. Preserve real rejected source only evidence for non-promotion. R34 latest legit father still passes all original canonical on exact70874 source. external 0.072 ms requirement still unmet at elapsed. Do not claim speed peak fraction or D64 short as overall improvement. Next work should choose an independent branch from R34, not repeat Q16 global union materialization, original symmetric XOR topping or tune same denominators under random aliases.
