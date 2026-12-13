# E01 development census, first slice

Enumerate every scalar behavior expressible at depth ≤2 using the E00 grammar, deduplicating intermediate truth tables. Count the 86 depth ≤1 behaviors separately from the new ones. Retain constants and identity. No vector sampling, training, learner comparison or holdout. Use the same uniform behavioral reference space (depth ≤2) for both strata.

Generate one fixed order by shuffling indices 0…511 with Python Random(7002). Record compatible scalar behavior counts after 0, 1, 2, 3, 4, 5, 8, 16, 32 inputs. Record first singleton through 32, unsolved at 32, and fraction uniquely identified by 10. Report all behaviors including unresolved. Check equivalence to the independent exhaustive table set and invariance of the depth ≤1 subset. Stop at this profile for review. One passive order measures ambiguity under that order only.
