# TODO: Add ROC Curves to Parkinson's Detection

## Status: [IN PROGRESS] ⏳

### Step 1: ✅ [DONE] Create this TODO.md

### Step 2: [PENDING] Add ROC imports to parkinson_audio_full.py
- Line ~110: `from sklearn.metrics import roc_curve, auc, roc_auc_score`

### Step 3: [PENDING] Fix SVM probability=True
- In train_ml_model(), SVM clf line

### Step 4: [PENDING] Add y_proba and roc_auc to train_ml_model()
- y_proba = cross_val_predict(..., method='predict_proba')[:,1]
- roc_auc = roc_auc_score(y, y_proba)
- Add to return dict: 'roc_auc', 'y_true', 'y_proba'

### Step 5: [PENDING] Add plot_roc_curves() function after main()
- Plot all ROC curves
- Save roc_curves_all_models.png

### Step 6: [PENDING] Call plot_roc_curves() in main()
- After numerical summary
- roc_results = {f\"{dur}_{model}\": res ...}

### Step 7: [PENDING] Update summary_num DataFrame with AUC
- Add \"ROC AUC\": f\"{res['roc_auc']:.4f}\"

### Step 8: [PENDING] Test pipeline
- python parkinson_audio_full.py --full
- Verify PNG + CSV + console output

**Next:** Proceed to Step 2-3 (imports + train_ml_model edits)

