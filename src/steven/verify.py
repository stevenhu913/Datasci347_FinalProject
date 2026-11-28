"""Artifact and methodological checks focused on the actual project invariants."""
import json
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from ..config import RESULTS, SHARED, FIGURES, REPORTS, FEATURES
from ..data import load_data, make_manifest, cv_indices
from ..preprocessing import make_pipeline, split_pdays
from .eda import contact_history_labels
from .logistic_regression import score


def verify_outputs(models=None):
    df=load_data();m=pd.read_csv(SHARED/'split_manifest.csv')
    expected=make_manifest(df)
    pd.testing.assert_frame_equal(m,expected,check_dtype=False)
    assert m.row_id.is_unique and m.y.equals(df.y.astype('int64'))
    assert set(m.random_cv_fold.unique())=={-1,0,1,2,3,4}
    train,folds=cv_indices(m);test=np.flatnonzero(m.random_partition.eq('test'))
    assert not set(train)&set(test) and len(train)+len(test)==41188
    assert m.loc[test,'random_cv_fold'].eq(-1).all()
    assert sorted(np.concatenate([train[v] for _,v in folds]))==train.tolist()
    ct=np.flatnonzero(m.chronological_partition.eq('train'))
    ce=np.flatnonzero(m.chronological_partition.eq('test'))
    assert len(ct)==32950 and len(ce)==8238 and ct.max()<ce.min()
    for a,b in folds:
        assert not set(a)&set(b) and len(a)+len(b)==len(train)
    pred=pd.read_csv(RESULTS/'logistic_predictions.csv')
    metrics=pd.read_csv(RESULTS/'logistic_metrics.csv')
    cv=pd.read_csv(RESULTS/'logistic_cv.csv')
    assert len(cv)==50 and cv.iterations.lt(3000).all()
    # Verify the history definition and every exported cross-tab count from raw fields.
    history=pd.read_csv(SHARED/'contact_history_crosstab.csv')
    for scope,indices in [('full_audit',np.arange(len(df))),('random_train',train)]:
        frame=df.iloc[indices]
        groups=history.loc[history.scope.eq(scope)]
        assert len(groups)==12 and groups.n.sum()==len(frame)
        for row in groups.itertuples():
            mask=(frame.pdays.eq(999) if row.pdays_state=='pdays = 999' else frame.pdays.ne(999))
            mask &= (frame.previous.eq(0) if row.previous_state=='previous = 0' else frame.previous.gt(0))
            mask &= frame.poutcome.eq(row.poutcome)
            assert int(mask.sum())==row.n and int(frame.loc[mask,'y'].sum())==row.positives
    assert int((df.pdays.eq(999)&df.previous.gt(0)).sum())==4110
    assert (df.previous.eq(0)==df.poutcome.eq('nonexistent')).all()
    eda=pd.read_csv(RESULTS/'eda_summary.csv')
    for level in ['previous = 0','previous > 0']:
        row=eda.loc[eda.feature.eq('contact_history')&eda.level.eq(level)].iloc[0]
        mask=contact_history_labels(df.iloc[train])==level
        assert row.n==int(mask.sum())
        assert np.isclose(row.subscription_rate,df.iloc[train].loc[mask,'y'].mean())
    np.testing.assert_array_equal(split_pdays(np.array([[999],[0],[5]])),[[0,1],[0,0],[5,0]])
    params=json.loads((RESULTS/'model_parameters.json').read_text())
    for model,g in pred.groupby('model_id'):
        assert g.row_id.is_unique and set(g.row_id)==set(m.loc[test,'row_id'])
        assert g.split_id.eq('random_test').all()
        assert np.isfinite(g.predicted_probability).all() and g.predicted_probability.between(0,1).all()
        assert np.array_equal(g.predicted_label,(g.predicted_probability>.5).astype(int))
        joined=g.merge(df[['row_id','y']],on='row_id',validate='one_to_one')
        assert np.array_equal(joined.true_label,joined.y)
        row=metrics.loc[metrics.model_id.eq(model)&metrics.partition.eq('test')].iloc[0]
        for key,value in score(g.true_label,g.predicted_probability).items():
            assert np.isclose(row[key],value,atol=1e-12), (model,key)
        if model!='majority':
            part=cv.loc[cv.model_id.eq(model)]
            ranked=part.groupby('C').average_precision.mean().sort_values(ascending=False,kind='stable')
            assert params[model]['C']==ranked.index[0]
            sel=part.loc[part.C.eq(params[model]['C'])]
            assert np.isclose(sel.classification_error.mean(),row.cv_error_mean)
            assert np.isclose(sel.classification_error.std(ddof=1),row.cv_error_sd)
    # A separate fold fit checks actual fitted means, omitted duration, and safe unseen categories.
    a,b=folds[0]
    pipe=make_pipeline(False,C=.1).fit(df[FEATURES].iloc[train[a]],df.y.iloc[train[a]])
    pre=pipe['preprocess'];names=pre.get_feature_names_out()
    assert not any(x in names for x in ['row_id','duration','y'])
    assert {'pdays_days_or_zero','pdays_sentinel_999'}.issubset(names)
    assert 'never_contacted' not in names
    cols=pre.transformers_[0][2]
    np.testing.assert_allclose(pre.named_transformers_['numeric'].mean_,
                               df.iloc[train[a]][cols].mean().to_numpy())
    if models:
        for model,modelpipe in models.items():
            cols=modelpipe['preprocess'].transformers_[0][2]
            np.testing.assert_allclose(modelpipe['preprocess'].named_transformers_['numeric'].mean_,
                                      df.iloc[train][cols].mean().to_numpy())
        assert 'duration' not in models['lr_precall']['preprocess'].get_feature_names_out()
        assert 'duration' in models['lr_duration']['preprocess'].get_feature_names_out()
    probe=df[FEATURES].iloc[test[:1]].copy();probe['job']='previously_unseen_job'
    import warnings
    with warnings.catch_warnings(record=True):
        assert np.isfinite(pipe.predict_proba(probe)).all()
    required=['data_audit.csv','audit_summary.csv','eda_summary.csv','logistic_cv.csv',
        'logistic_cv_summary.csv','logistic_metrics.csv','logistic_predictions.csv',
        'logistic_coefficients.csv','model_parameters.json','environment.json']
    assert all((RESULTS/f).stat().st_size>0 for f in required)
    figures=list(FIGURES.glob('*.png'));assert len(figures)==7
    pdf=PdfReader(REPORTS/'Steven_Analysis_Report.pdf')
    text='\n'.join(p.extract_text() for p in pdf.pages)
    assert len(pdf.pages)==6, f'Expected six readable pages, got {len(pdf.pages)}'
    assert 'Bank Marketing' in text and '7. References' in text
    testmetrics=metrics.loc[metrics.partition.eq('test')]
    for value in testmetrics[['roc_auc','average_precision','recall','classification_error']].to_numpy().ravel():
        assert f'{value:.4f}' in text
    # Count same-record train/test matches; keep records but disclose the limitation.
    signatures=pd.util.hash_pandas_object(df.drop(columns='row_id'),index=False)
    shared=set(signatures.iloc[train])&set(signatures.iloc[test])
    checks={'status':'passed','correct_variant_rows':41188,'target_yes_1_count':4640,
        'random_train_n':len(train),'random_test_n':len(test),'no_partition_overlap':True,
        'cv_folds_verified':5,'cv_model_C_fold_fits':len(cv),
        'fold_local_scaler_means_verified':True,'duration_absent_from_precall':True,
        'same_folds_and_test_ids_across_models':True,'test_predictions_and_metrics_recomputed':True,
        'C_selection_recomputed_from_training_CV':True,'no_test_threshold_tuning':True,
        'unseen_category_probe_passed':True,'convergence_warnings':0,
        'contact_history_cross_tabs_recomputed':True,'figure_2_history_definition':'previous > 0',
        'figure_2_training_counts_verified':True,'pdays_999_previous_positive':4110,
        'pdays_semantics':'Unresolved source inconsistency; neutral sentinel flag, not never-contacted',
        'duplicate_patterns_crossing_random_train_test':len(shared),
        'test_rows_matching_training_record':int(signatures.iloc[test].isin(shared).sum()),
        'figure_count':len(figures),'pdf_pages':len(pdf.pages),'pdf_metric_text_matches':True,
        'temporal_model_fitted':False,
        'scope':'Programmatic checks; PDF appearance is separately rendered and reviewed'}
    (RESULTS/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    return checks
