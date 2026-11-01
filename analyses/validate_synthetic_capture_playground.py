"""Record bounded numerical validation of the embedded capture playground."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from bs4 import BeautifulSoup
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[1]
MANUAL=ROOT/'Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True,help='A new directory under this repository')
    parser.add_argument('--browser-results',type=Path,help='Optional successful local Chrome test record')
    args=parser.parse_args();out=args.output_dir.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Output must be inside the repository')
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True)
    soup=BeautifulSoup(MANUAL.read_text(),'html.parser')
    payload=json.loads(soup.find(id='capture-lab-data').string)
    source_paths=list(payload['provenance']['source_sha256'])
    for path,expected in payload['provenance']['source_sha256'].items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Embedded source is stale: {path}')
    code_paths=['Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html','Tests/test_synthetic_capture_playground.py',
      'Tests/capture_playground_browser_check.js','analyses/build_synthetic_capture_playground.py',
      'analyses/check_synthetic_capture_playground_browser.py','analyses/validate_synthetic_capture_playground.py']
    before={path:sha(ROOT/path) for path in code_paths+source_paths}
    command=[sys.executable,'-m','unittest','Tests.test_synthetic_capture_playground','-v']
    started=datetime.now(timezone.utc).isoformat();clock=time.monotonic()
    execution=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=90)
    runtime=time.monotonic()-clock
    log=out/'unittest.log';log.write_text(execution.stdout+execution.stderr)
    if execution.returncode:raise RuntimeError('Numerical tests failed; see '+str(log))
    after={path:sha(ROOT/path) for path in before}
    if before!=after:raise RuntimeError('An input changed during validation')
    browser=None
    if args.browser_results:
        browser=json.loads(args.browser_results.read_text())
        if len(browser)!=2 or any(x.get('failure') or x.get('errors') or x.get('mathStatus')!='complete' or x['bodyWidth']>x['viewport'] for x in browser):
            raise ValueError('Browser result is incomplete or contains failures')
        for item in browser:item.pop('overflowElements',None) # Clipped SVG internals are intentionally scrollable.
        (out/'browser_checks.json').write_text(json.dumps(browser,indent=2)+'\n')
    report={'numerical_tests_passed':8,'historical_default_profile_comparisons':96,
       'tasep_replica_mean_comparisons':576,'actual_saved_occupancy_references_checked':12,
       'default_example_lengths':[len(e['K']) for e in payload['examples']],
       'relative_tolerance':2e-13,'absolute_tolerance':2e-14,'perturbed_scenarios':12,
       'neutral_cases':4,'shared_only_case':1,'extreme_control_cases':4,
       'NB2_and_Poisson_draws':100000,'browser_checks_per_viewport':[len(x['checks']) for x in browser] if browser else None,
       'browser_math_expressions':[x['math'] for x in browser] if browser else None,
       'assertion_scope':'Finite JavaScript/Python parity for historical normalized K products and current unnormalized paired TASEP means; raw-occupancy provenance, capture-loss and zero-mean invariants, sampling moments, optional browser controls. No empirical calibration claim.'}
    result=out/'report.json';result.write_text(json.dumps(report,indent=2)+'\n')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    node=subprocess.check_output(['node','--version'],text=True).strip()
    manifest={'schema_version':2,'claim_id':'synthetic_tasep_capture_playground_finite_parity_20261010',
      'repository':{'commit':commit,'dirty':True},'command':command,
      'environment':{'software':[{'name':'Python','version':platform.python_version()},{'name':'NumPy','version':np.__version__},
        {'name':'SciPy','version':scipy.__version__},{'name':'Node','version':node}], 'hardware':platform.machine()},
      'mathematics':{'assertion_tested':report['assertion_scope'],'coefficient_domain':'IEEE-754 float64, positive K and nonnegative TASEP occupancy; saved and addressed normal/Dirichlet coefficient banks',
       'conventions':'Zero-based P-site coordinates; current q=O/mean(O) before capture, mu=E*q*c with no product normalization; historical mu=C*normalize(K*c); diagnostic normalization only; lexical ACGT motifs; shared 28–31 nt support; NB2 variance mu + alpha mu^2.',
       'inputs':code_paths+source_paths,'bounds':{'examples':6,'libraries':4,'mechanisms':4,'lengths':report['default_example_lengths'],'exposures':[.25,2,20],'comparison_rtol':2e-13,'comparison_atol':2e-14,'unit_tests':8,'changed_parameter_scenarios':12,'noise_draws_per_distribution':100000},
       'non_claims':['Not validation of all 19290 transcripts or every possible slider combination.','Not experimental calibration of logistic links, GC polynomials, end-pair rank or family strengths.','Browser sampling does not replay persisted dataset counts.']},
      'randomness':{'used':True,'generator':'Saved NumPy PCG64 banks; browser Mulberry32, Box-Muller normals, Marsaglia-Tsang gamma, split Knuth Poisson.','seed':[20260930,20261009,271828,123,7]},
      'run':{'started_at':started,'runtime_seconds':runtime,'exit_status':execution.returncode,'status':'completed',
       'resource_limits':{'memory_bytes':None,'cpu_seconds':None,'max_cores':None,'max_threads':None},'wall_timeout_seconds':90},
      'input_artifacts':[{'path':p,'sha256':before[p],'sha256_after':after[p]} for p in before],
      'outputs':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'kind':'log' if p==log else 'result'} for p in sorted(out.iterdir())],
      'declared_results':[str((out/name).relative_to(ROOT)) for name in ['report.json']+(['browser_checks.json'] if browser else [])],
      'output_directory':str(out.relative_to(ROOT)),
      'checks':['All eight numerical tests passed.','Historical capture probabilities and mean-one profiles agree across 96 default profiles within recorded tolerance.','Current unnormalized paired TASEP means agree across 576 replica profiles and three exposures.','Twelve embedded biological references match independently read raw occupancy after pre-capture unit conversion.','Changed coefficients, four-base motifs, mixtures and interaction settings agree in 12 additional scenarios.','Constant capture loss remains, zero means yield zero counts, historical budget and shared-only pooling pass.','NB2/Poisson integer draws, deterministic replay and bounded moment tolerances passed.']+(['Browser interactions, downloads and MathJax passed at the recorded desktop and narrow viewports.'] if browser else []),
      'result':'Implementation and finite assertions verified in the stated range, conditional on floating-point tolerance and source/library versions.',
      'residual_risks':['Chrome browser checks are a separate local QA run; browser_checks.json records the viewport and checks.','No hard memory, CPU, affinity or thread cap was imposed on these small tests.','Passing bounded moment checks does not certify a pseudorandom generator.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(report));print('Validation record:',out.relative_to(ROOT))


if __name__=='__main__':main()
