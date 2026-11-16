### anticipatory

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| anticipatory=0.05 | 0.1935 | 0.0164 | 0.1478 | 510 | 3 |
| anticipatory=0.1 | 0.2081 | 0.0270 | 0.1324 | 465 | 3 |
| anticipatory=0.25 | 0.2321 | 0.0375 | 0.1230 | 467 | 3 |
| anticipatory=0.5 | 0.2291 | 0.0264 | 0.1276 | 481 | 3 |

### hidden

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| hidden=[16] | 0.1844 | 0.0294 | 0.1327 | 582 | 3 |
| hidden=[256] | 0.2076 | 0.0041 | 0.1374 | 556 | 3 |
| hidden=[64] | 0.2081 | 0.0270 | 0.1324 | 587 | 3 |

### learn_every

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| learn_every=16 | 0.2054 | 0.0037 | 0.1622 | 842 | 3 |
| learn_every=256 | 0.1446 | 0.0179 | 0.1254 | 466 | 3 |
| learn_every=64 | 0.2081 | 0.0270 | 0.1324 | 545 | 3 |

### replay_capacity

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| replay_capacity=10000 | 0.2302 | 0.0400 | 0.1324 | 541 | 3 |
| replay_capacity=200000 | 0.2081 | 0.0270 | 0.1324 | 553 | 3 |
| replay_capacity=50000 | 0.2299 | 0.0443 | 0.1287 | 558 | 3 |

### reservoir_capacity

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| reservoir_capacity=20000 | 0.2034 | 0.0249 | 0.1326 | 529 | 3 |
| reservoir_capacity=200000 | 0.2081 | 0.0270 | 0.1324 | 535 | 3 |
| reservoir_capacity=2000000 | 0.2081 | 0.0270 | 0.1324 | 635 | 3 |
