"""One-command reproduction, including notebook execution."""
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
    md("""# Bank marketing and logistic regression

Steven Hu · DATASCI 347

Can we identify likely subscribers without knowing how long the call lasted? I compared logistic regression with and without call duration on the same test records.""")
    code('from pathlib import Path\nimport sys\nroot = Path.cwd()\nif not (root / "src").exists():\n    root = root.parent\nassert (root / "src").exists(), "Run from project root or notebooks/"\nif str(root) not in sys.path:\n    sys.path.insert(0, str(root))\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nfrom src.config import RESULTS, SHARED, FIGURES, REPORTS\nfrom src.steven.workflow import run_analysis')
    md("""## Fitting both models

The next cell runs the analysis and replaces the local tables, plots and report. I used only the random training rows for the exploratory plots and chose C by five-fold average precision. Each fold learns its own scaling and category levels.""")
    code('verification = run_analysis()\nverification')
    md("""## Contact history

Of the 41,188 records, 4,640 show a subscription. The history fields disagree on 4,110 rows where `pdays=999` but `previous>0`. I kept both values. Figure 2 counts a previous contact when `previous>0`.""")
    code('display(pd.read_csv(RESULTS / "audit_summary.csv"))\ndisplay(pd.read_csv(SHARED / "split_summary.csv"))\ndisplay(pd.read_csv(SHARED / "contact_history_crosstab.csv"))\ndisplay(pd.read_csv(SHARED / "data_dictionary.csv"))')
    md("""## Patterns in the training records

Each group shows its sample size. An asterisk marks fewer than 100 contacts. The blocks in Figure 3 follow the original row order because the file lacks exact dates.""")
    code('for name in ["01_customer_profiles", "02_contact_history", "03_imbalance_duration_sequence", "04_quality_redundancy"]:\n    display(Image(filename=str(FIGURES / (name + ".png"))))\ndisplay(pd.read_csv(RESULTS / "eda_summary.csv"))')
    md("""## Choosing the penalty

Smaller C means stronger shrinkage. I selected C by mean validation AP, then evaluated both models at the same probability cutoff of 0.5. Notice how many subscribers the majority baseline misses despite its high accuracy.""")
    code('display(pd.read_csv(RESULTS / "logistic_cv_summary.csv"))\ndisplay(pd.read_csv(RESULTS / "logistic_metrics.csv"))\nfor name in ["05_roc_pr", "06_confusion_matrices"]:\n    display(Image(filename=str(FIGURES / (name + ".png"))))')
    md("""## Coefficients

For a numerical predictor, each coefficient refers to one training standard deviation. For a category, it compares that level with the omitted one. Several economic indicators move together, so the model can spread their association across coefficients.""")
    code('display(Image(filename=str(FIGURES / "07_coefficients.png")))\ndisplay(pd.read_csv(RESULTS / "logistic_coefficients.csv").query("model_id == \'lr_precall\'"))')
    md("""## Conclusion

The model without duration missed most subscribers at the 0.5 cutoff. For a bank with a fixed number of calls, the next question is how many subscribers appear near the top of the ranking. The [budget comparison](../reports/targeting_results.md) uses the scores from this analysis.""")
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
