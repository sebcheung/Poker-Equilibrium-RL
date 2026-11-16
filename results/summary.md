### kuhn_poker

| method | iterations | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|---|
| CFR (OpenSpiel C++) | 10,000 | 0.0001 | - | 0.0001 | 0 | 1 |
| CFR+ (OpenSpiel C++) | 10,000 | 0.0000 | - | 0.0000 | 0 | 1 |
| Deep CFR (ours) | 300 | 0.0256 | 0.0118 | 0.0125 | 368 | 5 |
| NFSP (ours) | 1,000,000 | 0.2137 | 0.0295 | 0.1303 | 736 | 5 |
| Deep CFR (OpenSpiel) | 300 | 0.0286 | 0.0058 | 0.0194 | 509 | 3 |
| NFSP (OpenSpiel) | 1,000,000 | 0.2064 | 0.0012 | 0.1269 | 1783 | 3 |

### leduc_poker

| method | iterations | final | sd | best checkpoint | train (s) | seeds |
|---|---|---|---|---|---|---|
| CFR (OpenSpiel C++) | 2,000 | 0.0068 | - | 0.0068 | 48 | 1 |
| CFR+ (OpenSpiel C++) | 2,000 | 0.0001 | - | 0.0001 | 57 | 1 |
| Deep CFR (ours) | 300 | 0.2808 | 0.0112 | 0.2578 | 844 | 5 |
| NFSP (ours) | 3,000,000 | 1.0886 | 0.1125 | 1.0712 | 2631 | 5 |
| Deep CFR (OpenSpiel) | 300 | 0.1659 | 0.0143 | 0.1597 | 1662 | 3 |
| NFSP (OpenSpiel) | 1,000,000 | 1.5258 | 0.0233 | 1.5258 | 1830 | 3 |
