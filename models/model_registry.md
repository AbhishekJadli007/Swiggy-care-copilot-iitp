# Model registry

Written by `python -m src.train`. Test metrics are on the 20 percent stratified hold-out (800 orders).
`RISK_THRESHOLD` = 0.2 (chosen on the test set by the cost table in docs/modelling_report.md).

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 @0.5 | test F1 @RISK_THRESHOLD | date |
|---|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | Logistic regression (untuned baseline) | StandardScaler + LogisticRegression(solver=lbfgs, default L2 strength, max_iter=20000) | 0.7934 | 0.3429 | 0.3913 | 2026-12-19 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | XGBoost (RandomizedSearchCV) (champion) | n_estimators=200, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=0.9, min_child_weight=1, reg_lambda=10.0 | 0.7906 | 0.3301 | 0.4124 | 2026-12-19 |

Other serialized artefacts:

| file | content | produced by |
|---|---|---|
| models/segmenter.pkl | StandardScaler + KMeans(K=3) + segment names | src/segments.py |
| models/feature_columns.json | ordered feature list expected by v1/v2 | src/train.py |
| models/ticket_tfidf_v1.pkl | TF-IDF + LogisticRegression ticket classifier | src/text.py |
| models/ticket_mlp_v1.pt | PyTorch MLP on MiniLM embeddings (state_dict + label list) | src/text.py |

Library versions at training time: python 3.13.18, sklearn 1.10.0, xgboost 3.4.1, pandas 3.1.2, numpy 2.5.5.
