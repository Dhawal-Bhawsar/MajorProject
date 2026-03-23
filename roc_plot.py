def plot_roc_curves(roc_results):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import roc_curve
    
    if not roc_results:
        print("❌ No ROC results")
        return
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(roc_results)))
    for i, (name, res) in enumerate(roc_results.items()):
        y_true = np.array(res['y_true'])
        y_proba = np.array(res['y_proba'])
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = res['roc_auc']
        
        ax.plot(fpr, tpr, color=colors[i], lw=3, 
                label=f'{name} (AUC={roc_auc:.3f})')
    
    # Baseline
    ax.plot([0,1], [0,1], 'k--', lw=2, alpha=0.7, label='Random (AUC=0.5)')
    
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    ax.set_title('ROC Curves - Parkinson Detection\\n(All Models + Durations)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('roc_curves_all_models.png', dpi=300, bbox_inches='tight')
    plt.show(block=False)
