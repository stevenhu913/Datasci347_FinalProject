from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'bank-additional-full.csv'
SHARED = ROOT / 'results' / 'shared'
RESULTS = ROOT / 'results' / 'steven'
FIGURES = RESULTS / 'figures'
REPORTS = ROOT / 'reports'
SEED = 347
CS = [0.01, 0.1, 1, 10, 100]
NUMERIC = ['age', 'duration', 'campaign', 'pdays', 'previous', 'emp_var_rate',
           'cons_price_idx', 'cons_conf_idx', 'euribor3m', 'nr_employed']
CATEGORICAL = ['job', 'marital', 'education', 'default', 'housing', 'loan',
               'contact', 'month', 'day_of_week', 'poutcome']
FEATURES = NUMERIC + CATEGORICAL
MODELS = {'lr_duration': True, 'lr_precall': False}
LABELS = {'majority': 'Always no', 'lr_duration': 'LR with duration',
          'lr_precall': 'LR without duration'}
UCI_URL = 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
