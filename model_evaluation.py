from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, RocCurveDisplay, auc
import matplotlib.pyplot as plt
import pandas as pd

def show_roc_curve(y, scores, save=False):
    fpr, tpr, thresholds = roc_curve(y, scores[:, 1])
    roc_auc = auc(fpr, tpr)
    if save:
        pd.DataFrame({'Threshold': thresholds, 'FPR': fpr, 'TPR': tpr}).to_csv('results/tpr_vs_fpr.csv', index=False)
    disp = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc)
    disp.plot()
    plt.savefig('results/tpr_vs_fpr.png')

def show_confusion_matrix(y, scores, threshold):
    disp = ConfusionMatrixDisplay(confusion_matrix(y, scores[:, 1] > threshold))
    disp.plot()
    plt.savefig(f'results/confusion_matrix-at-threshold-{threshold}.png')
