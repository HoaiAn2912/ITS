import numpy as np


def binary_metrics(y_true, probabilities, threshold=0.5):
    true = np.asarray(y_true,dtype=int)
    probs = np.asarray(probabilities,dtype=float)
    if len(true) != len(probs):
        raise ValueError('labels and probabilities differ in length')
    if not len(true):
        return {k:None for k in ('accuracy','recall_sensitivity','specificity','precision_score','f1_score','roc_auc')} | {'confusion_matrix':None}
    pred = (probs >= threshold).astype(int)
    tp = int(((true==1)&(pred==1)).sum())
    tn = int(((true==0)&(pred==0)).sum())
    fp = int(((true==0)&(pred==1)).sum())
    fn = int(((true==1)&(pred==0)).sum())
    ratio = lambda a,b: float(a/b) if b else None
    recall = ratio(tp,tp+fn)
    specificity = ratio(tn,tn+fp)
    precision = ratio(tp,tp+fp)
    f1 = ratio(2*tp,2*tp+fp+fn)
    auc = None
    positives = probs[true==1]
    negatives = probs[true==0]
    if len(positives) and len(negatives):
        auc = float(((positives[:,None]>negatives).sum()+.5*(positives[:,None]==negatives).sum())/
                    (len(positives)*len(negatives)))
    return dict(accuracy=ratio(tp+tn,len(true)),recall_sensitivity=recall,specificity=specificity,
                precision_score=precision,f1_score=f1,roc_auc=auc,
                confusion_matrix=dict(tn=tn,fp=fp,fn=fn,tp=tp))
