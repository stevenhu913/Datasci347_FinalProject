"""Paired five-fold training CV, locked test evaluation, and reusable predictions."""
import json
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)

from ..config import CS, MODELS, LABELS, RESULTS, FEATURES
from ..data import cv_indices
from ..preprocessing import make_pipeline
from .eda import save


def score(y, p):
    pred = (p > .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(classification_error=1-accuracy_score(y, pred), accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred), precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
        roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def run_models(df, manifest):
    train, folds = cv_indices(manifest)
    test = np.flatnonzero(manifest.random_partition.eq('test'))
    X, y = df[FEATURES], df.y
    cvrows, metrics, predictions, models, coefficients, settings = [], [], [], {}, [], {}
    # Raise rather than silently suppress convergence problems.
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for model, include_duration in MODELS.items():
            print(f'Fitting {model}: {len(CS)} C values x 5 folds', flush=True)
            for C in CS:
                for k, (fit, valid) in enumerate(folds):
                    pipe=make_pipeline(include_duration,C)
                    pipe.fit(X.iloc[train[fit]],y.iloc[train[fit]])
                    p=pipe.predict_proba(X.iloc[train[valid]])[:,1]
                    cvrows.append(dict(model_id=model,C=C,fold=k,n_train=len(fit),n_validation=len(valid),
                        classification_error=score(y.iloc[train[valid]],p)['classification_error'],
                        average_precision=average_precision_score(y.iloc[train[valid]],p),
                        iterations=int(pipe['model'].n_iter_[0])))
            c=pd.DataFrame(cvrows);c=c.loc[c.model_id.eq(model)]
            ranks=c.groupby('C').average_precision.mean().sort_values(ascending=False,kind='stable')
            best=float(ranks.index[0]);selected=c.loc[c.C.eq(best)]
            pipe=make_pipeline(include_duration,best).fit(X.iloc[train],y.iloc[train])
            models[model]=pipe
            settings[model]={'C':best,'selection':'maximum mean 5-fold training average precision; exact ties favor smaller C',
                'solver':'lbfgs','penalty':'l2','max_iter':3000,'tol':1e-7,'threshold':.5,
                'iterations':int(pipe['model'].n_iter_[0]),'original_inputs':20 if include_duration else 19,
                'transformed_inputs':len(pipe['preprocess'].get_feature_names_out())}
            for partition,indices in [('train',train),('test',test)]:
                p=pipe.predict_proba(X.iloc[indices])[:,1]
                metrics.append(dict(model_id=model,protocol='random',partition=partition,n=len(indices),
                    C=best,cv_error_mean=selected.classification_error.mean(),
                    cv_error_sd=selected.classification_error.std(ddof=1),
                    cv_ap_mean=selected.average_precision.mean(),**score(y.iloc[indices],p)))
                if partition=='test':
                    predictions.append(pd.DataFrame({'row_id':df.row_id.iloc[indices].to_numpy(),
                        'true_label':y.iloc[indices].to_numpy(),'split_id':'random_test',
                        'model_id':model,'predicted_probability':p,'predicted_label':(p>.5).astype(int)}))
            enc=pipe['preprocess'].named_transformers_['categorical']
            references=dict(zip(enc.feature_names_in_,[cat[0] for cat in enc.categories_]))
            settings[model]['categorical_references']=references
            for name,value in zip(pipe['preprocess'].get_feature_names_out(),pipe['model'].coef_[0]):
                coefficients.append(dict(model_id=model,feature=name,coefficient=value,odds_ratio=np.exp(value),
                    interpretation='per training SD' if name in list(pipe['preprocess'].transformers_[0][2])+['pdays_days_or_zero','pdays_sentinel_999'] else 'relative to first training category'))
            coefficients.append(dict(model_id=model,feature='intercept',coefficient=pipe['model'].intercept_[0],
                                     odds_ratio=np.exp(pipe['model'].intercept_[0]),interpretation='intercept'))
    for partition,indices in [('train',train),('test',test)]:
        p=np.zeros(len(indices))
        fold_errors=[float(y.iloc[train[v]].mean()) for _,v in folds]
        metrics.append(dict(model_id='majority',protocol='random',partition=partition,n=len(indices),
            C=np.nan,cv_error_mean=np.mean(fold_errors),cv_error_sd=np.std(fold_errors,ddof=1),
            cv_ap_mean=np.mean(fold_errors),**score(y.iloc[indices],p)))
        if partition=='test':predictions.append(pd.DataFrame({'row_id':df.row_id.iloc[indices].to_numpy(),
            'true_label':y.iloc[indices].to_numpy(),'split_id':'random_test','model_id':'majority',
            'predicted_probability':p,'predicted_label':0}))
    cv=pd.DataFrame(cvrows);m=pd.DataFrame(metrics);pred=pd.concat(predictions,ignore_index=True)
    coef=pd.DataFrame(coefficients)
    cv.to_csv(RESULTS/'logistic_cv.csv',index=False)
    cv.groupby(['model_id','C']).agg(cv_error_mean=('classification_error','mean'),
        cv_error_sd=('classification_error','std'),cv_ap_mean=('average_precision','mean'),
        cv_ap_sd=('average_precision','std')).reset_index().to_csv(RESULTS/'logistic_cv_summary.csv',index=False)
    m.to_csv(RESULTS/'logistic_metrics.csv',index=False);pred.to_csv(RESULTS/'logistic_predictions.csv',index=False)
    coef.to_csv(RESULTS/'logistic_coefficients.csv',index=False)
    (RESULTS/'model_parameters.json').write_text(json.dumps(settings,indent=2)+'\n')
    model_figures(pred,coef)
    return models


def model_figures(pred,coef):
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    prevalence=pred.loc[pred.model_id.eq('lr_precall'),'true_label'].mean()
    for model,ls in [('lr_duration','-'),('lr_precall','--')]:
        g=pred.loc[pred.model_id.eq(model)];y=g.true_label;p=g.predicted_probability
        fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
        ax[0].plot(fpr,tpr,color='black',ls=ls,label=f'{LABELS[model]} (AUC={roc_auc_score(y,p):.3f})')
        ax[1].plot(recall,precision,color='black',ls=ls,label=f'{LABELS[model]} (AP={average_precision_score(y,p):.3f})')
    ax[0].plot([0,1],[0,1],':',color='0.6');ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='A. ROC: random test')
    ax[1].axhline(prevalence,color='0.6',ls=':',label=f'Prevalence={prevalence:.3f}')
    ax[1].set(xlabel='Recall',ylabel='Precision',title='B. Precision-recall: random test')
    for a in ax:a.legend(fontsize=6.8);a.set_xlim(0,1);a.set_ylim(0,1.03)
    save(fig,'05_roc_pr')
    fig,ax=plt.subplots(1,3,figsize=(9,2.9))
    for a,model in zip(ax,['majority','lr_duration','lr_precall']):
        g=pred.loc[pred.model_id.eq(model)]
        cm=confusion_matrix(g.true_label,g.predicted_label)
        a.imshow(cm,cmap='Greys',vmin=0,vmax=cm.max()*1.3)
        for (i,j),v in np.ndenumerate(cm):a.text(j,i,f'{v:,}',ha='center',va='center',color='white' if v>cm.max()*.6 else 'black')
        a.set_xticks([0,1],['No','Yes']);a.set_yticks([0,1],['No','Yes'])
        a.set_xlabel('Predicted');a.set_ylabel('True');a.set_title(LABELS[model],fontsize=10)
    save(fig,'06_confusion_matrices')
    c=coef.loc[coef.model_id.eq('lr_precall') & coef.feature.ne('intercept')].sort_values('coefficient')
    c=pd.concat([c.head(6),c.tail(6)])
    fig,ax=plt.subplots(figsize=(8.8,3.6))
    ax.barh(c.feature,c.coefficient,color='0.7',edgecolor='black',linewidth=.5)
    ax.axvline(0,color='black',linewidth=.7);ax.set_xlabel('Regularized log-odds coefficient')
    ax.set_title('Largest coefficient magnitudes: duration-free LR (scales differ)')
    ax.tick_params(axis='y',labelsize=8)
    save(fig,'07_coefficients')
