### advantage_capacity

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| advantage_capacity=10000 | 0.0283 | 0.0065 | 0.0189 | 195 | 3 |
| advantage_capacity=100000 | 0.0323 | 0.0102 | 0.0117 | 166 | 3 |
| advantage_capacity=1000000 | 0.0323 | 0.0102 | 0.0117 | 179 | 3 |

### advantage_hidden

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| advantage_hidden=[16,16] | 0.0911 | 0.0042 | 0.0606 | 163 | 3 |
| advantage_hidden=[256,256] | 0.0219 | 0.0098 | 0.0125 | 498 | 3 |
| advantage_hidden=[64,64] | 0.0323 | 0.0102 | 0.0117 | 186 | 3 |

### advantage_train_steps

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| advantage_train_steps=200 | 0.0323 | 0.0102 | 0.0117 | 213 | 3 |
| advantage_train_steps=50 | 0.1226 | 0.0081 | 0.0761 | 59 | 3 |
| advantage_train_steps=800 | 0.0157 | 0.0072 | 0.0127 | 814 | 3 |

### traversals

| setting | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|
| traversals=100 | 0.0323 | 0.0102 | 0.0117 | 191 | 3 |
| traversals=25 | 0.0188 | 0.0076 | 0.0154 | 212 | 3 |
| traversals=400 | 0.0181 | 0.0044 | 0.0130 | 210 | 3 |
