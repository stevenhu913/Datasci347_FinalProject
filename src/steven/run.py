"""One-command reproduction, including actual notebook execution."""
import os
import argparse
from pathlib import Path
import sys
import tempfile
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager
from ..config import ROOT, RESULTS


def execute_in_process(notebook):
    """Run this analysis in a fresh CLI process where kernel sockets are unavailable."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        result.raise_error()
        cell.execution_count = result.execution_count
        cell.outputs = [
            nbf.v4.new_output('display_data', data=item.data, metadata=item.metadata)
            for item in captured.outputs
        ]
        for name in ('stdout', 'stderr'):
            text = getattr(captured, name)
            if text:
                cell.outputs.append(nbf.v4.new_output('stream', name=name, text=text))
    nbf.validate(notebook)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in-process', action='store_true',
                        help='Execute cells with IPython without opening Jupyter sockets')
    args = parser.parse_args(argv)
    runtime=Path(tempfile.mkdtemp(prefix='datasci347-'))
    os.environ.setdefault('MPLCONFIGDIR',str(runtime/'matplotlib'))
    os.environ.setdefault('IPYTHONDIR',str(runtime/'ipython'))
    os.environ.setdefault('JUPYTER_RUNTIME_DIR',str(runtime/'jupyter'))
    nb=nbf.v4.new_notebook()
    def md(s):nb.cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):nb.cells.append(nbf.v4.new_code_cell(s))
    md('# Bank Marketing: Data Exploration and Logistic Regression\n\nSteven Hu - DATASCI 347. '
       'This notebook executes the real-data analysis using reusable functions in `src/`. '
       'Use the project root or the notebooks folder as your working directory. '
       'The duration-inclusive model is a retrospective diagnostic only.')
    code('from pathlib import Path\nimport sys\nroot = Path.cwd()\nif not (root / "src").exists():\n    root = root.parent\nassert (root / "src").exists(), "Run from project root or notebooks/"\nif str(root) not in sys.path:\n    sys.path.insert(0, str(root))\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nfrom src.config import RESULTS, SHARED, FIGURES, REPORTS\nfrom src.steven.workflow import run_analysis')
    md('## Setup and complete experiment\n\nThe workflow validates the exact UCI variant, preserves all observations, '
       'loads committed seed-347 manifests, and restricts model-development EDA to random training rows. '
       'Every CV fit includes its own preprocessing. C is selected using training AP; no test threshold tuning occurs. '
       'The chronological manifest is handed to Lucas without fitting his models. '
       'Run the following cell to regenerate the analysis, CSVs, figures, Markdown, and PDF.')
    code('verification = run_analysis()\nverification')
    md('## Data audit and shared partitions\n\nThe raw file has 41,188 rows and 4,640 positives. '
       'Unknown categories and 12 excess identical records remain. The sentinel pdays=999 becomes an indicator '
       'and a separate recorded-days value; it is not a never-contacted flag. Figure 2 uses previous>0 for prior history. '
       'The source-field discrepancy is preserved and exported; stable row IDs are excluded from predictors.')
    code('display(pd.read_csv(RESULTS / "audit_summary.csv"))\ndisplay(pd.read_csv(SHARED / "split_summary.csv"))\ndisplay(pd.read_csv(SHARED / "contact_history_crosstab.csv"))\ndisplay(pd.read_csv(SHARED / "data_dictionary.csv"))')
    md('## Training EDA\n\nCounts accompany subgroup rates; asterisks flag n < 100. '
       'Sequential blocks denote source position, not invented dates. Associations are descriptive. '
       'Detailed numerical interpretations are generated from these same tables in the report below.')
    code('for name in ["01_customer_profiles", "02_contact_history", "03_imbalance_duration_sequence", "04_quality_redundancy"]:\n    display(Image(filename=str(FIGURES / (name + ".png"))))\ndisplay(pd.read_csv(RESULTS / "eda_summary.csv"))')
    md('## Logistic regression comparison\n\nSmaller C implies stronger L2 regularization. '
       'CV classification error is zero-one loss at p > 0.5; AP is the selection metric. '
       'CV SD describes fold variability rather than a confidence interval. The same validation and test rows '
       'are used for both input sets. The majority baseline has zero recall despite high accuracy.')
    code('display(pd.read_csv(RESULTS / "logistic_cv_summary.csv"))\ndisplay(pd.read_csv(RESULTS / "logistic_metrics.csv"))\nfor name in ["05_roc_pr", "06_confusion_matrices"]:\n    display(Image(filename=str(FIGURES / (name + ".png"))))')
    md('## Coefficients, interpretation, and limits\n\nNumerical coefficients refer to one training SD; categorical '
       'coefficients compare to the first training category. Shrinkage and correlated economic predictors limit '
       'magnitude comparisons. Duration-free does not establish deployment safety: contact plans, as-of counts, '
       'economic release dates, and client snapshots require verification. This is not causal marketing lift.')
    code('display(Image(filename=str(FIGURES / "07_coefficients.png")))\ndisplay(pd.read_csv(RESULTS / "logistic_coefficients.csv").query("model_id == \'lr_precall\'"))')
    md('## Written results and conclusion\n\nThe following document is generated from the exported results. '
       'All team models use the shared manifest, and integration and contact-budget analysis reuse saved held-out probabilities. '
       'No GitHub changes occur during notebook execution.\n\n'
       'The duration-free logistic baseline ranks historical contacts better than the constant classifier. '
       'Duration-inclusive performance is a retrospective diagnostic. Feature availability and later-record '
       'performance still need separate checks.')
    code('display(Markdown((REPORTS / "steven_results.md").read_text()))\nprint("Report PDF: reports/Steven_Analysis_Report.pdf")\nprint("Verification:", verification["status"])')
    nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':sys.version.split()[0]}}
    target=ROOT/'notebooks'/'steven_analysis.ipynb'
    nbf.write(nb,target)
    print('Executing notebook and full experiment...', flush=True)
    if args.in_process:
        execute_in_process(nb)
        nbf.write(nb, target)
    else:
        km = KernelManager(kernel_name='python3')
        km.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(nb, km=km, timeout=1200, resources={'metadata': {'path': str(ROOT)}})
        try:
            client.execute()
        finally:
            if km.has_kernel:
                km.shutdown_kernel(now=True)
            nbf.write(nb, target)
    assert all(c.execution_count is not None for c in nb.cells if c.cell_type=='code')
    import json
    status=json.loads((RESULTS/'verification.json').read_text())
    status['notebook_executed_start_to_finish']=True
    status['notebook_code_cells']=sum(c.cell_type=='code' for c in nb.cells)
    (RESULTS/'verification.json').write_text(json.dumps(status,indent=2)+'\n')
    print('Complete: notebooks/steven_analysis.ipynb\nReport PDF: reports/Steven_Analysis_Report.pdf',flush=True)


if __name__=='__main__':
    main()
