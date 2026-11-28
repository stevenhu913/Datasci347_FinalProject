"""Single implementation called by the executable analysis notebook."""
import json
import platform
import sys
import numpy as np
import pandas as pd
import sklearn
import matplotlib
from threadpoolctl import threadpool_limits
from ..config import RESULTS, SHARED, FIGURES, REPORTS
from ..data import load_data, make_manifest, save_shared, data_dictionary
from .eda import audit, audit_contact_history, run_eda
from .logistic_regression import run_models
from .report import make_report
from .verify import verify_outputs
from .duplicate_sensitivity import summarize_duplicate_sensitivity


def run_analysis():
    for p in [RESULTS,SHARED,FIGURES,REPORTS]:p.mkdir(parents=True,exist_ok=True)
    env={'python':platform.python_version(),'platform':platform.platform(),
         'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
         'matplotlib':matplotlib.__version__,'implementation':platform.python_implementation()}
    (RESULTS/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    df=load_data();manifest=make_manifest(df)
    save_shared(df,manifest);data_dictionary(df)
    audit(df);audit_contact_history(df,manifest)
    run_eda(df.loc[manifest.random_partition.eq('train')])
    with threadpool_limits(limits=1):
        models=run_models(df,manifest)
    summarize_duplicate_sensitivity(df,manifest)
    outputs=make_report();checks=verify_outputs(models)
    print('Analysis, reports, and verification complete.')
    return checks
