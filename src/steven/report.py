"""Build the academic PDF and Markdown from the same measured results."""
import json
import platform
from html import escape
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                               Image, PageBreak)
from ..config import RESULTS, SHARED, FIGURES, REPORTS, LABELS


def make_report():
    metrics=pd.read_csv(RESULTS/'logistic_metrics.csv')
    test=metrics.loc[metrics.partition.eq('test')].set_index('model_id')
    train=metrics.loc[metrics.partition.eq('train')].set_index('model_id')
    cv=pd.read_csv(RESULTS/'logistic_cv_summary.csv')
    params=json.loads((RESULTS/'model_parameters.json').read_text())
    audit=pd.read_csv(RESULTS/'audit_summary.csv',index_col=0).value
    eda=pd.read_csv(RESULTS/'eda_summary.csv')
    unknown=pd.read_csv(RESULTS/'unknown_summary.csv')
    duration=pd.read_csv(RESULTS/'duration_summary.csv',index_col=0)
    splits=pd.read_csv(SHARED/'split_summary.csv')
    history=pd.read_csv(SHARED/'contact_history_audit.csv').set_index('scope')
    sensitivity=pd.read_csv(RESULTS/'duplicate_sensitivity.csv')
    max_auc_change=np.ceil(sensitivity.loc[sensitivity.metric.eq('roc_auc'),'change'].abs().max()*1e7)/1e7
    max_ap_change=np.ceil(sensitivity.loc[sensitivity.metric.eq('average_precision'),'change'].abs().max()*1e7)/1e7
    corr=pd.read_csv(RESULTS/'training_correlations.csv',index_col=0)
    coef=pd.read_csv(RESULTS/'logistic_coefficients.csv')
    co=coef.loc[coef.model_id.eq('lr_precall')].set_index('feature')
    env=json.loads((RESULTS/'environment.json').read_text())
    d=test.loc['lr_duration'];p=test.loc['lr_precall'];b=test.loc['majority']
    def pct(v):return f'{100*v:.2f}%'
    def subgroup(feature,level):return eda.loc[eda.feature.eq(feature)&eda.level.astype(str).eq(str(level))].iloc[0]
    def grouptext(r):return f'{pct(r.subscription_rate)} (n={int(r.n):,})'
    success=subgroup('poutcome','success');nonexistent=subgroup('poutcome','nonexistent')
    blocks=eda.loc[eda.feature.eq('source_block')].copy()
    blocks['block']=blocks.level.astype(int);blocks=blocks.sort_values('block')
    default=unknown.loc[unknown.feature.eq('default')]
    un=default.loc[default.group.eq('unknown')].iloc[0]
    kn=default.loc[default.group.eq('known')].iloc[0]

    title='Bank Marketing: Data Exploration and Logistic Regression'
    abstract=(f'This analysis asks whether bank campaign outcomes can be predicted from information available before a call. '
        f'Using 41,188 UCI records, I compared L2 logistic regression with all 20 original inputs against the same method '
        f'with duration excluded. Five-fold training cross-validation selected regularization strength by average precision (AP). '
        f'On the common 8,238-record random test set, removing duration changed ROC-AUC from {d.roc_auc:.3f} to {p.roc_auc:.3f}, '
        f'AP from {d.average_precision:.3f} to {p.average_precision:.3f}, and classification error from {pct(d.classification_error)} '
        f'to {pct(p.classification_error)}. The duration-free model recalled {pct(p.recall)} of subscribers at threshold 0.5. '
        f'These are retrospective results; remaining feature availability and temporal generalization still require verification.')
    introduction=('The bank has to choose whom to call before it knows how long a conversation will last. '
        'I fitted the same logistic model twice to see how much the recorded call length helps predict a term deposit (y=1). '
        'The model with duration shows what we can infer after a call. I use the model without it to rank contacts.')
    setup1=(f'The UCI file bank-additional-full.csv contains 41,188 records, 20 inputs, and 4,640 positive outcomes '
        f'({pct(audit.positive_rate)}). UCI orders records from May 2008 to November 2010, but complete timestamps and customer IDs '
        f'are absent [1]. '
        f'The audit found {int(audit.null_cells)} null cells, {int(audit.duplicate_excess_rows)} excess identical records, and '
        f'{int(audit.pdays_999_count):,} records with pdays=999. All observations, extreme values, and unknown categories were retained. '
        f'A stable source row ID supports joins; it is not a customer ID and never enters the model.')
    setup2=('Numerical columns are standardized; categorical columns use one-hot encoding with the alphabetically first '
        'training category omitted. Literal unknown labels are retained. Unseen categories map to zero indicators, equivalent to '
        'the reference encoding; this is safe computationally but cannot learn a new category effect. The pdays sentinel is represented '
        'by recorded days (zero when pdays=999) plus a neutral pdays_sentinel_999 flag; it does not identify all prior contact history. This uses the same original inputs and does '
        'not remove records. ColumnTransformer and Pipeline refit every learned transform within each CV training fold.')
    setup3=('The random 80/20 split is stratified with seed 347; the training set has 32,950 records (3,712 positives) and the '
        'test set 8,238 (928 positives). Five shuffled stratified folds use the same seed and identical row assignments for both models. '
        'The same file also identifies the earliest 32,950 records for the separate chronological experiment. '
        'Some later records are in the random training set, so the chronological analysis starts with new fits.')
    formula=('For input x, p(x)=1/[1+exp(-(beta_0+x^T beta))], so beta_0+x^T beta is the log odds of subscription. '
        'Labels are positive when p>0.5. L2 penalizes squared coefficients (excluding the intercept), shrinking estimates to reduce '
        'variance at the cost of bias. Smaller C means stronger regularization. Both models use lbfgs, tolerance 1e-7, and at most '
        '3,000 iterations. The grid C={0.01, 0.1, 1, 10, 100} is selected by maximum mean CV AP; exact ties favor smaller C. '
        'Test outcomes do not select C or thresholds. CV error is zero-one loss, averaged over five folds with sample SD [3-5].')
    compute=(f'Computing environment: Python {env["python"]}, {env["platform"]}; NumPy {env["numpy"]}, pandas {env["pandas"]}, '
        f'scikit-learn {env["sklearn"]}, matplotlib {env["matplotlib"]}. All fits converged. '
        'Training error describes fitted data; CV error estimates validation performance during selection, and held-out error evaluates '
        'the selected fit. The same folds were used to select C and report its validation score, so that score may be optimistic.')

    eda1=(f'All model-development plots use only the random training set. In age groups, subscription rates were '
        f'{grouptext(subgroup("age_band","17-29"))} for ages 17-29 and {grouptext(subgroup("age_band","60+"))} for ages 60+. '
        f'These differences reflect observed campaign composition, not causal age effects. Figure 1 also shows occupation, education, '
        f'credit status, and loan groups, with counts to expose sparse categories. The dataset has no account-balance predictor; '
        f'financial characteristics here are limited to credit default and loan indicators.')
    eda2=(f'Prior campaign success was associated with a subscription rate of {grouptext(success)}, compared with '
        f'{grouptext(nonexistent)} when poutcome=nonexistent. Figure 2 defines history by previous>0, not pdays!=999. '
        f'The full-file audit found {int(history.loc["full_audit","pdays_999_previous_positive"]):,} records with pdays=999, '
        f'previous>0, and poutcome=failure; previous=0 agrees exactly with poutcome=nonexistent. '
        f'The source labels 999 as no prior contact, but that meaning is inconsistent here. We preserve all fields and flag '
        f'the unresolved semantics. Contact-count associations do not establish effects of additional calls.')
    eda3=(f'Training call-duration medians were {duration.loc[0,"median"]:.0f} seconds for non-subscribers and '
        f'{duration.loc[1,"median"]:.0f} seconds for subscribers. Figure 3B displays durations up to 1,800 seconds for readability; '
        f'longer observations remain in analysis. Rates across source deciles range from {pct(blocks.subscription_rate.min())} '
        f'to {pct(blocks.subscription_rate.max())}. Source blocks are order-based, not reconstructed calendar dates. '
        f'Because this plot uses random training rows across the source period, it is not a substitute for a future-period evaluation.')
    eda4=(f'Euribor and the number-employed indicator have training Pearson correlation r={corr.loc["euribor3m","nr_employed"]:.3f}; '
        f'Euribor and employment variation have r={corr.loc["euribor3m","emp_var_rate"]:.3f}. Such redundancy can distribute '
        f'coefficient effects across predictors. The raw pdays correlation includes its sentinel and should not be read as a pure '
        f'elapsed-time relation. Credit-default unknown labels have subscription rate {grouptext(un)}, versus {grouptext(kn)} '
        f'for known labels. Unknown is informative about the recording process, not evidence of a particular credit status.')
    result1=(f'CV selected C={params["lr_duration"]["C"]:g} with duration and C={params["lr_precall"]["C"]:g} without duration. '
        'Table 1 shows all grid values; classification error is at threshold 0.5, while AP summarizes probability ranking. '
        'AP is the recall-increment-weighted mean of precision, not trapezoidal PR-AUC [6]. '
        f'The always-no baseline has CV error {100*b.cv_error_mean:.2f}% +/- {100*b.cv_error_sd:.2f} percentage points. '
        'The reported CV SD measures fold variability, not a confidence interval or uncertainty from future distribution shift.')
    result2=(f'The always-no model attains {pct(b.accuracy)} accuracy yet has zero recall and F1: it misses all 928 test '
        f'subscribers. Its constant score gives ROC-AUC 0.5 and AP equal to prevalence. The duration-free LR improves AP to '
        f'{p.average_precision:.3f}, but at threshold 0.5 it identifies only {int(p.tp)} subscribers and misses {int(p.fn)}. '
        f'The with-duration LR identifies {int(d.tp)} subscribers. No alternative threshold was selected.')
    gap=(f'Removing duration increases held-out classification error by '
        f'{100*(p.classification_error-d.classification_error):.2f} percentage points, decreases ROC-AUC by '
        f'{d.roc_auc-p.roc_auc:.3f}, decreases AP by {d.average_precision-p.average_precision:.3f}, and decreases recall by '
        f'{100*(d.recall-p.recall):.2f} percentage points. Selected-C CV error rises by '
        f'{100*(p.cv_error_mean-d.cv_error_mean):.2f} percentage points. Training errors are {pct(train.loc["lr_duration","classification_error"])} '
        f'with duration and {pct(train.loc["lr_precall","classification_error"])} without it. '
        'The paired comparison quantifies dependence on post-call information; its higher performance is not available before calling.')

    ref=params['lr_precall']['categorical_references']
    coefficients=(f'Positive coefficients increase conditional log odds; negative ones decrease them. For example, '
        f'poutcome_success has coefficient {co.loc["poutcome_success","coefficient"]:.3f} '
        f'(odds ratio {co.loc["poutcome_success","odds_ratio"]:.2f}) relative to previous outcome {ref["poutcome"]}, holding '
        f'other encoded inputs fixed. contact_telephone has coefficient {co.loc["contact_telephone","coefficient"]:.3f} '
        f'relative to {ref["contact"]}; campaign has coefficient {co.loc["campaign","coefficient"]:.3f} per training SD. '
        f'One-hot coefficients compare against an omitted category; numerical coefficients refer to one training SD, '
        f'including the binary pdays-sentinel flag. Figure 7 therefore compares conditional effects on different input scales, '
        f'not universal feature importance. L2 shrinks coefficients, and correlated economic predictors can redistribute effects '
        f'or change signs across samples. No coefficient is a causal effect. All coefficients and reference categories are exported.')
    availability=('Even without duration, the file describes the last call. I would check whether the bank had already '
        'chosen the channel and date at the time it ranked customers. The campaign count includes the current call. '
        'It would need to be reconstructed from the contact log. Interest rates and other economic indicators also '
        'need to match the values published by that date.')
    limits=('Random splits mix earlier and later campaigns. An economic indicator might identify a period that occurs '
        'in both training and testing. The chronological XGBoost experiment examines this concern separately. '
        'Four test records exactly match training records. Excluding those four predictions without refitting changes '
        f'ROC-AUC by at most {max_auc_change:.7f} and AP by {max_ap_change:.7f}. Recall and F1 stay the same. '
        'The original analysis retains all rows. Without customer IDs, I cannot rule out other repeated customers. '
        'I used one split and did not separately calibrate probabilities or estimate uncertainty intervals.')
    conclusion=(f'Without call length, logistic regression reached ROC-AUC {p.roc_auc:.3f} and AP {p.average_precision:.3f}. '
        f'At the 0.5 cutoff, it identified {int(p.tp)} of 928 subscribers ({pct(p.recall)}). Including duration '
        f'increased that count to {int(d.tp)}, but a bank cannot use the length of a future call to decide whom to contact. '
        'For a fixed call budget I would compare the highest ranked records directly. A new campaign would be needed '
        'to measure whether calling those customers increases subscriptions.')
    files=('The file results/shared/split_manifest.csv records the training and test assignments and the five validation '
        'folds. Join it to results/steven/logistic_predictions.csv on row_id. Each test record has a score for each '
        'logistic model and a constant zero score for the majority baseline. The latter represents a prediction of '
        'no subscription for every customer.')
    refs=[
        '[1] Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5K306. https://archive.ics.uci.edu/dataset/222/bank+marketing. Variant-specific bank-additional-names.txt verified from archive.',
        '[2] Moro, S., Cortez, P., and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems 62, 22-31. DOI: 10.1016/j.dss.2014.03.001.',
        '[3] Xiong, R. (2026). DATASCI 347, Lecture 3: Classification, September 9, pp. 11-16.',
        '[4] Xiong, R. (2026). DATASCI 347, Lecture 7: Cross-Validation, September 23, pp. 4, 12, 16, 22.',
        '[5] Xiong, R. (2026). DATASCI 347, Lecture 9: Regularization, September 30, pp. 9-10, 20-21.',
        '[6] scikit-learn documentation: LogisticRegression and average_precision_score. https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html .',
        '[7] DATASCI 347 Course Project - 2026 Fall, pp. 3-4; Bank Marketing Project Proposal, p. 2 and pp. 3-5.'
    ]

    # Every number below is read from generated result files.
    cvtable=[['C','Duration CV error','No-duration CV error','Duration AP','No-duration AP']]
    for C in [.01,.1,1,10,100]:
        a=cv.loc[cv.model_id.eq('lr_duration')&cv.C.eq(C)].iloc[0]
        z=cv.loc[cv.model_id.eq('lr_precall')&cv.C.eq(C)].iloc[0]
        cvtable.append([f'{C:g}',f'{100*a.cv_error_mean:.2f} +/- {100*a.cv_error_sd:.2f}%',
            f'{100*z.cv_error_mean:.2f} +/- {100*z.cv_error_sd:.2f}%',f'{a.cv_ap_mean:.4f}',f'{z.cv_ap_mean:.4f}'])
    metrictable=[['Random-test metric','Always no','LR + duration','LR - duration']]
    for key,label in [('classification_error','Classification error'),('accuracy','Accuracy'),
        ('balanced_accuracy','Balanced accuracy'),('precision','Precision'),('recall','Recall'),
        ('f1','F1'),('roc_auc','ROC-AUC'),('average_precision','Average precision')]:
        metrictable.append([label]+[f'{test.loc[k,key]:.4f}' for k in ['majority','lr_duration','lr_precall']])
    splittable=[['Protocol','Partition','N','Positive N','Positive rate']]+[
        [r.protocol,r.partition,f'{r.n:,}',f'{r.positives:,}',pct(r.positive_rate)] for r in splits.itertuples()]

    body=ParagraphStyle('body',fontName='Times-Roman',fontSize=10,leading=12.7,spaceAfter=7)
    heading=ParagraphStyle('heading',parent=body,fontName='Times-Bold',fontSize=12,leading=15,spaceBefore=2,spaceAfter=8)
    caption=ParagraphStyle('caption',parent=body,fontSize=8.3,leading=10.2,spaceAfter=8)
    title_style=ParagraphStyle('title',parent=heading,fontSize=16,leading=19,alignment=TA_CENTER,spaceAfter=7)
    story=[]
    def para(text,style=body):story.append(Paragraph(escape(text),style))
    def head(text):para(text,heading)
    def image(name,width,height,cap):
        story.append(Image(str(FIGURES/(name+'.png')),width=width*inch,height=height*inch,kind='proportional'))
        para(cap,caption)
    def table(data,widths=None):
        cells=[[Paragraph(escape(str(c)),ParagraphStyle('cell',parent=body,fontSize=8.5,leading=10,spaceAfter=0)) for c in row] for row in data]
        t=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1)
        t.setStyle(TableStyle([('LINEBELOW',(0,0),(-1,0),.7,colors.black),
            ('LINEABOVE',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,-1),(-1,-1),.5,colors.black),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        story.append(t);story.append(Spacer(1,7))
    def newpage():story.append(PageBreak())
    para(title,title_style);para('Steven Hu | Emory DATASCI 347 | November 28, 2026',ParagraphStyle('author',parent=body,alignment=TA_CENTER))
    head('Abstract');para(abstract)
    head('1. Introduction');para(introduction)
    head('2. Experimental Setup');para(setup1);para(setup2);para(setup3);para(formula);para(compute)
    newpage();head('3. Exploratory Data Analysis');para(eda1)
    image('01_customer_profiles',6.9,4.35,'Figure 1. Subscription rates by customer characteristics in random training data. Counts are printed beside bars; * marks n < 100. Small groups should not support strong conclusions.')
    para(eda2)
    image('02_contact_history',6.9,2.0,'Figure 2. Prior outcomes, history defined as previous=0 versus previous>0, and current campaign contacts. Counts use random training records; pdays=999 is not treated as proof of no prior contacts. Cross-tabs are exported in results/shared/.')
    newpage();head('3. Exploratory Data Analysis (continued)');para(eda3)
    image('03_imbalance_duration_sequence',6.9,2.05,'Figure 3. Training-set class counts, class-specific duration densities, and subscription rates by original source decile. Numbers above sequential points are training counts.')
    para(eda4)
    image('04_quality_redundancy',6.9,2.65,'Figure 4. Training numerical correlations and unknown-label subscription rates. Unknown and known subgroup counts are exported in unknown_summary.csv. No unknown labels or numerical extremes were deleted.')
    head('Shared partition summary');table(splittable,[90,80,65,80,100])
    para('The random split preserves outcome prevalence. The chronological split exposes a different outcome mix; its held-out outcomes were not used to choose the random-protocol models.',caption)
    newpage();head('4. Results');para(result1)
    table(cvtable,[35,122,132,92,116]);para('Table 1. Five-fold validation classification error (mean +/- sample SD in percentage points) and mean AP. The selected row can differ by feature set because selection uses AP, not error.',caption)
    table(metrictable,[170,90,110,110]);para('Table 2. Common random held-out test set, threshold p > 0.5. CV classification error at the selected C is reported in Table 1; training and test records are disjoint.',caption)
    para(result2)
    image('05_roc_pr',6.9,2.5,'Figure 5. Random-test ROC and precision-recall curves. Line styles distinguish models; the PR reference is test prevalence. AP is not trapezoidal PR-AUC.')
    newpage();head('4. Results: duration comparison');para(gap)
    image('06_confusion_matrices',6.9,2.15,'Figure 6. Random-test confusion matrices at p > 0.5. Rows show true labels and columns predicted labels; subscriber misses are the lower-left entries.')
    head('5. Discussion');para(coefficients)
    image('07_coefficients',6.9,2.65,'Figure 7. Six most positive and six most negative non-intercept coefficients of duration-free LR. Numerical effects are per training SD; categorical effects are relative to omitted categories.')
    newpage();head('5. Discussion (continued)');para(availability);para(limits)
    head('6. Conclusion');para(conclusion)
    head('Data and code');para(files)
    para('To repeat the analysis in a fresh copy of the repository, install requirements.txt and run python -m src.steven.run from the project root.',caption)
    head('7. References')
    for r in refs:para(r,ParagraphStyle('ref',parent=caption,fontSize=8,leading=9.5,spaceAfter=5))
    def footer(canvas,doc):
        canvas.setFont('Times-Roman',8);canvas.drawString(42,25,'Steven Hu | Bank Marketing')
        canvas.drawRightString(570,25,str(doc.page))
    doc=SimpleDocTemplate(str(REPORTS/'Steven_Analysis_Report.pdf'),pagesize=(612,792),
        leftMargin=42,rightMargin=42,topMargin=35,bottomMargin=38,
        title=title,author='Steven Hu')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

    def mdtable(rows):return '\n'.join(['| '+' | '.join(map(str,rows[0]))+' |',
        '| '+' | '.join(['---']*len(rows[0]))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows[1:]])
    def mdfig(name,cap):return f'![{cap}](../results/steven/figures/{name}.png)\n\n{cap}'
    markdown=f'''# {title}

Steven Hu | Emory DATASCI 347 | November 28, 2026

## Abstract
{abstract}

## Introduction
{introduction}

## Setup
{setup1}

{setup2}

{setup3}

{formula}

{compute}

{mdtable(splittable)}

Install Python 3.13, create a virtual environment, and run:

```bash
python -m pip install -r requirements.txt
python -m src.steven.run
```

This downloads the UCI file if necessary and rebuilds the tables, figures and report. Run the command in a fresh copy to keep the original results. See [data sources](../data/README.md) and [instructions for the full project](../REPRODUCING.md).

## Results
### Training exploratory analysis
{eda1}

{mdfig('01_customer_profiles','Figure 1. Customer profiles; counts shown, * n < 100.')}

{eda2}

{mdfig('02_contact_history','Figure 2. Prior history uses previous=0 versus previous>0; counts shown. The pdays sentinel does not define this grouping.')}

{eda3}

{mdfig('03_imbalance_duration_sequence','Figure 3. Imbalance, post-call durations, and sequential source blocks.')}

{eda4}

{mdfig('04_quality_redundancy','Figure 4. Numerical redundancy and unknown labels.')}

### Logistic regression
{result1}

{mdtable(cvtable)}

{mdtable(metrictable)}

{result2}

{gap}

{mdfig('05_roc_pr','Figure 5. Test ROC and precision-recall curves.')}

{mdfig('06_confusion_matrices','Figure 6. Test confusion matrices.')}

## Discussion
{coefficients}

{mdfig('07_coefficients','Figure 7. Duration-free coefficients; conditional scales differ.')}

{availability}

{limits}

## Conclusion
{conclusion}

### Reproducing the analysis
{files}

The [analysis notebook](../notebooks/steven_analysis.ipynb), [tables and figures](../results/steven/) and [PDF report](../reports/Steven_Analysis_Report.pdf) use the same data and split.

## References
'''+ '\n\n'.join(refs)+'\n'
    (REPORTS/'steven_results.md').write_text(markdown)
    return {'pdf': str(REPORTS/'Steven_Analysis_Report.pdf'), 'markdown': str(REPORTS/'steven_results.md')}
