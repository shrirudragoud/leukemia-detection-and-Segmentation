# FBPTAT cross-validation

5 contiguous session-aware folds per class, embargo 37 image numbers, validation stretch 2 folds after the test fold; configuration of each family chosen by validation macro-F1; pooled out-of-fold predictions (temperature-scaled for FBPTT and BPTT); 95% cluster-bootstrap CI over groups

| Model | Balanced accuracy | 95% CI | Macro-F1 | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| FBPTT (selected nu) | 0.879 | 0.849 to 0.906 | 0.874 | 0.970 | 0.963 | 0.883 |
| BPTT (selected lr) | 0.879 | 0.849 to 0.905 | 0.874 | 0.972 | 0.962 | 0.887 |
| Logistic, image-mean features | 0.867 | 0.843 to 0.889 | 0.862 | 0.963 | 0.970 | 0.905 |

FBPTT minus BPTT, balanced accuracy: +0.000 (95% CI -0.006 to +0.007, p = 0.882).
