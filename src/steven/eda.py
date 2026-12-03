"""Audit all observations; use only random training observations for development EDA."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import RESULTS, SHARED, FIGURES, NUMERIC, CATEGORICAL


def contact_history_labels(df):
    """Use recorded pre-campaign contact count, not a contradictory recency sentinel."""
    return np.where(df.previous.gt(0), 'previous > 0', 'previous = 0')


def audit_contact_history(df, manifest):
    """Export source-field cross-tabs separately for the full audit and training EDA."""
    tables, detailed, summaries = [], [], []
    levels = pd.MultiIndex.from_product(
        [['pdays = 999', 'pdays != 999'], ['previous = 0', 'previous > 0'],
         ['nonexistent', 'failure', 'success']],
        names=['pdays_state', 'previous_state', 'poutcome'])
    for scope, frame in [('full_audit', df),
                         ('random_train', df.loc[manifest.random_partition.eq('train')])]:
        d = frame.copy()
        d['pdays_state'] = np.where(d.pdays.eq(999), 'pdays = 999', 'pdays != 999')
        d['previous_state'] = contact_history_labels(d)
        c = d.groupby(['pdays_state', 'previous_state', 'poutcome']).agg(
            n=('y', 'size'), positives=('y', 'sum')).reindex(levels, fill_value=0).reset_index()
        c.insert(0, 'scope', scope)
        c['subscription_rate'] = c.positives / c.n.replace(0, np.nan)
        tables.append(c)
        exact = d.groupby(['pdays', 'previous', 'poutcome']).agg(
            n=('y', 'size'), positives=('y', 'sum')).reset_index()
        exact.insert(0, 'scope', scope);detailed.append(exact)
        summaries.append(dict(scope=scope, n=len(d),
            pdays_999=int(d.pdays.eq(999).sum()), previous_positive=int(d.previous.gt(0).sum()),
            pdays_999_previous_positive=int((d.pdays.eq(999) & d.previous.gt(0)).sum()),
            previous_poutcome_disagreements=int((d.previous.eq(0) != d.poutcome.eq('nonexistent')).sum()),
            finite_pdays_previous_zero=int((d.pdays.ne(999) & d.previous.eq(0)).sum())))
    pd.concat(tables, ignore_index=True).to_csv(SHARED / 'contact_history_crosstab.csv', index=False)
    pd.concat(detailed, ignore_index=True).to_csv(SHARED / 'contact_history_exact_crosstab.csv', index=False)
    pd.DataFrame(summaries).to_csv(SHARED / 'contact_history_audit.csv', index=False)
    return pd.DataFrame(summaries)


def style():
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.prop_cycle': plt.cycler(color=['black', '0.5', '0.25']),
        'savefig.dpi': 180})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / (name + '.png'), facecolor='white', bbox_inches='tight')
    plt.close(fig)


def audit(df):
    rows = []
    for c in df:
        rows.append(dict(feature=c, n=len(df), dtype=str(df[c].dtype),
                         missing=int(df[c].isna().sum()), unknown=int(df[c].eq('unknown').sum()),
                         unique=int(df[c].nunique())))
    pd.DataFrame(rows).to_csv(RESULTS / 'data_audit.csv', index=False)
    df[NUMERIC].describe().T.to_csv(RESULTS / 'numeric_audit.csv')
    info = {'rows_before': len(df), 'rows_after': len(df),
            'positive_count': int(df.y.sum()), 'positive_rate': float(df.y.mean()),
            'majority_accuracy': float(1 - df.y.mean()),
            'duplicate_excess_rows': int(df.drop(columns='row_id').duplicated().sum()),
            'pdays_999_count': int(df.pdays.eq(999).sum()),
            'null_cells': int(df.isna().sum().sum())}
    pd.Series(info, name='value').rename_axis('measure').to_csv(RESULTS / 'audit_summary.csv')
    return info


def run_eda(train):
    style()
    d = train.copy()
    d['age_band'] = pd.cut(d.age, [0, 29, 39, 49, 59, 120],
                           labels=['17-29', '30-39', '40-49', '50-59', '60+'])
    # Deciles refer to ORIGINAL source positions; rates use training records only.
    d['source_block'] = ((d.row_id.str.removeprefix('bank_').astype(int) - 1) * 10 // 41188 + 1)
    d['campaign_band'] = pd.cut(d.campaign, [0, 1, 2, 3, 5, 100],
                                labels=['1', '2', '3', '4-5', '6+'])
    d['contact_history'] = contact_history_labels(d)
    records = []
    features = CATEGORICAL + ['age_band', 'source_block', 'campaign_band', 'contact_history']
    for c in features:
        for level, g in d.groupby(c, observed=True):
            records.append(dict(feature=c, level=str(level), n=len(g), positives=int(g.y.sum()),
                                subscription_rate=g.y.mean(), small_n=len(g) < 100))
    summary = pd.DataFrame(records)
    summary.to_csv(RESULTS / 'eda_summary.csv', index=False)
    d[NUMERIC].describe().T.to_csv(RESULTS / 'training_numeric_summary.csv')
    corr = d[NUMERIC].corr()
    corr.to_csv(RESULTS / 'training_correlations.csv')
    duration = d.groupby('y').duration.agg(['count', 'median', 'mean', 'min', 'max'])
    duration.to_csv(RESULTS / 'duration_summary.csv')

    def subgroup(ax, feature, title):
        s = summary.loc[summary.feature.eq(feature)].copy()
        ax.barh(s.level, 100 * s.subscription_rate, color='0.72', edgecolor='black', linewidth=.5)
        for i, r in enumerate(s.itertuples()):
            ax.text(100 * r.subscription_rate + .25, i, f'n={r.n:,}' + ('*' if r.small_n else ''), fontsize=7)
        ax.set_xlim(0, max(100*s.subscription_rate.max()+13, 25))
        ax.set_xlabel('Subscription rate (%)'); ax.set_title(title, fontsize=10)
        ax.invert_yaxis()

    fig, ax = plt.subplots(2, 3, figsize=(11, 7.3))
    for a, c, title in zip(ax.flat, ['age_band','job','education','default','housing','loan'],
        ['Age','Occupation','Education','Credit default','Housing loan','Personal loan']):
        subgroup(a, c, title)
    fig.suptitle('Customer characteristics: random training set (* n < 100)', fontsize=11)
    save(fig, '01_customer_profiles')

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    for a, c, title in zip(ax, ['poutcome','contact_history','campaign_band'],
        ['Previous campaign outcome','Prior contact count (previous)','Current campaign contacts']):
        subgroup(a, c, title)
    save(fig, '02_contact_history')

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    rates = d.y.value_counts().sort_index()
    ax[0].bar(['No', 'Yes'], rates, color=['0.8','0.35'], edgecolor='black')
    for i, v in enumerate(rates):ax[0].text(i, v+400, f'{v:,}', ha='center', fontsize=8)
    ax[0].set_ylim(0, rates.max()*1.16); ax[0].set_ylabel('Training observations')
    ax[0].set_title('A. Class imbalance')
    for y, ls in [(0,'-'),(1,'--')]:
        vals = d.loc[d.y.eq(y), 'duration']
        ax[1].hist(vals, bins=np.arange(0, d.duration.max()+51, 50), density=True, histtype='step',
                   color='black', linestyle=ls, label=f'y={y}')
    ax[1].set_xlim(0,1800)
    ax[1].set_xlabel('Call duration (s; display 0-1,800)');ax[1].set_ylabel('Density')
    ax[1].legend(fontsize=7);ax[1].set_title('B. Post-call diagnostic')
    s = summary.loc[summary.feature.eq('source_block')].copy()
    s['block'] = s.level.astype(int);s = s.sort_values('block')
    ax[2].plot(s.block,100*s.subscription_rate,'ko-',ms=3)
    for r in s.itertuples():ax[2].annotate(f'{r.n:,}',(r.block,100*r.subscription_rate),
                                         xytext=(0,5),textcoords='offset points',ha='center',fontsize=6)
    ax[2].set_xticks(range(1,11));ax[2].set_xlabel('Sequential source decile (not dates)')
    ax[2].set_ylabel('Subscription rate (%)');ax[2].set_title('C. Variation along source order')
    save(fig, '03_imbalance_duration_sequence')

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9),gridspec_kw={'width_ratios':[1.4,1]})
    image=ax[0].imshow(corr,cmap='Greys',vmin=-1,vmax=1)
    short=['age','duration','campaign','pdays','previous','emp.var','price','confidence','euribor','employed']
    ax[0].set_xticks(range(10),short,rotation=55,ha='right',fontsize=7)
    ax[0].set_yticks(range(10),short,fontsize=7);fig.colorbar(image,ax=ax[0],shrink=.8,label='Pearson r')
    ax[0].set_title('A. Numerical redundancy (raw pdays sentinel)')
    unknown=[]
    for c in CATEGORICAL:
        mask=d[c].eq('unknown')
        if mask.any():
            for label,m in [('unknown',mask),('known',~mask)]:
                unknown.append(dict(feature=c,group=label,n=int(m.sum()),
                                    subscription_rate=float(d.loc[m,'y'].mean())))
    u=pd.DataFrame(unknown);u.to_csv(RESULTS/'unknown_summary.csv',index=False)
    for label,marker,ls in [('known','o','-'),('unknown','s','--')]:
        g=u.loc[u.group.eq(label)]
        ax[1].plot(g.feature,100*g.subscription_rate,color='black',marker=marker,
                   linestyle=ls,label=label)
    ax[1].tick_params(axis='x',rotation=40);ax[1].set_ylabel('Subscription rate (%)')
    ax[1].set_title('B. Unknown labels retained');ax[1].legend(fontsize=8)
    save(fig, '04_quality_redundancy')
    return summary
