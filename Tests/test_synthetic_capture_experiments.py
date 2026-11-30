"""Count preservation and multi-library test-export contracts."""
from pathlib import Path
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from run_synthetic_capture_experiments import (
    ROOT, convert_counts, export_shared, frozen_folds, make_config, panel_definitions, run_task,
)


class CaptureExperimentTests(unittest.TestCase):
    def test_adapter_preserves_fractional_mean_and_both_raw_replicas(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'raw.parquet';dest=root/'converted.parquet'
            rows=[{'transcript_id':'tx','sample':s,'rib_profile':v}
                  for s,v in [('x_rep1',[0.,1.,5.]),('x_rep2',[3.,2.,2.]),('x_mean',[1.5,1.5,3.5])]]
            pq.write_table(pa.Table.from_pylist(rows),source)
            stats=convert_counts(source,dest,{'tx'},{'tx':np.ones(3)})
            r=pq.read_table(dest).to_pylist()[0]
            self.assertEqual(r['ribo'],[1.5,1.5,3.5])
            self.assertEqual(r['ribo_cds_replicas'],[[0,1,5],[3,2,2]])
            self.assertEqual(stats['raw_reads'],13)
            self.assertEqual(len(r['ribo']),3)
            rows[2]['rib_profile'][1]=2.
            pq.write_table(pa.Table.from_pylist(rows),source)
            with self.assertRaisesRegex(ValueError,'consensus'):convert_counts(source,dest,{'tx'},{'tx':np.ones(3)})

    def test_export_handles_four_noncontiguous_dataset_ids_and_refuses_coordinate_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);prediction=root/'prediction.parquet';oracle=root/'oracle.parquet'
            pq.write_table(pa.Table.from_pylist([{'transcript_id':'tx','codon_ids':[1,2,3]}]),oracle)
            task={'dataset_ids':[2,4,9,12],'task_id':'test','arm':'gamma_unity'}
            rows=[{'transcript_id':'tx','dataset_id':i,'length':3,'mask':[True]*3,
                   'codon_ids':[1,2,3],'L_bio':[.5,1.,1.5],'gamma':[1.]*3} for i in task['dataset_ids']]
            pq.write_table(pa.Table.from_pylist(rows),prediction)
            self.assertEqual(export_shared(prediction,root/'L.parquet',['tx'],task,oracle),1)
            rows[-1]['codon_ids']=[1,2,4];pq.write_table(pa.Table.from_pylist(rows),prediction)
            with self.assertRaisesRegex(ValueError,'coordinates'):export_shared(prediction,root/'L.parquet',['tx'],task,oracle)
            rows[-1]['codon_ids']=[1,2,3];rows[-1]['L_bio']=[.4,1.,1.6]
            pq.write_table(pa.Table.from_pylist(rows),prediction)
            with self.assertRaisesRegex(ValueError,'depends'):export_shared(prediction,root/'L.parquet',['tx'],task,oracle)

    def test_model_pair_shares_data_split_loss_and_training_settings(self):
        base=yaml.safe_load((ROOT/'config/config_ribounmix_synthetic.yaml').read_text())
        design=yaml.safe_load((ROOT/'config/experiment_designs/synthetic_capture_experiments.yaml').read_text())
        names=['A1','A2','B1','B2']
        task={'task_id':'full','panel':'proposal1_end_motifs','depth':2.,'alpha':.1,
              'arm':'full_normalized','root':'/tmp/full','datasets':names}
        full=make_config(base,design,Path('/tmp/campaign'),task,names)
        task.update(task_id='unity',arm='gamma_unity',root='/tmp/unity')
        unity=make_config(base,design,Path('/tmp/campaign'),task,names)
        a,b=copy.deepcopy(full),copy.deepcopy(unity)
        for cfg in (a,b):
            cfg.pop('name');cfg['split'].pop('external_panel_name')
            for k in ('checkpoints','logs','results'):cfg['paths'].pop(k)
            cfg['model'].pop('mean_correction')
        self.assertEqual(a,b)
        self.assertEqual(full['experiment']['dataset'],names)
        self.assertEqual(full['model']['gamma_centering']['reference']['minimum_datasets'],2)
        self.assertEqual(full['callbacks']['best_validation_monitor'],'val_nb_nll_raw')
        self.assertTrue(full['model']['mass_conservation']);self.assertTrue(unity['model']['mass_conservation'])

    def test_panels_and_saved_fold_hashes(self):
        design=yaml.safe_load((ROOT/'config/experiment_designs/synthetic_capture_bias.yaml').read_text())
        panels=panel_definitions(design)
        self.assertEqual(len(panels['proposal1_end_motifs']),4)
        self.assertEqual(len(panels['all_sixteen']),16)
        self.assertEqual(len(set(panels['all_seventeen_with_control'])),17)
        folds=frozen_folds(ROOT/'config/splits/synthetic_capture_seed42.json')
        self.assertEqual({k:len(v) for k,v in folds.items()},{'train':15364,'validation':1920,'test':1920})

    def test_smoke_artifacts_are_refused_before_gpu_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'experiment_manifest.json').write_text(json.dumps({'smoke_only':True}))
            with self.assertRaisesRegex(ValueError,'Smoke artifacts'):run_task(root,0)

    def test_server_queues_keep_one_fit_per_gpu_and_propagate_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);shim=root/'python_shim'
            shim.write_text('#!'+sys.executable+'\n'+'''import json,os,sys
from pathlib import Path
if 'run_synthetic_capture_experiments.py' in sys.argv and '--resume-task' in sys.argv:
    args=sys.argv
    root=Path(args[args.index('--output-root')+1])
    index=int(args[args.index('--resume-task')+1])
    with (root/'executed.jsonl').open('a') as f:
        f.write(json.dumps({'index':index,'gpu':os.environ['CUDA_VISIBLE_DEVICES']})+'\\n')
    sys.exit(1 if str(index)==os.environ.get('MOCK_CAPTURE_FAIL_TASK') else 0)
os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
''')
            shim.chmod(0o700)
            for fail in (False,True):
                campaign=root/('fail' if fail else 'pass');campaign.mkdir()
                (campaign/'experiment_manifest.json').write_text(json.dumps({'smoke_only':False,'tasks':[{}]*4}))
                env=dict(os.environ,PYTHON_BIN=str(shim),CAPTURE_RUN_ROOT=str(campaign),GPU_IDS='0,1',CAPTURE_TASKS='all')
                if fail:env['MOCK_CAPTURE_FAIL_TASK']='1'
                result=subprocess.run(['bash',str(ROOT/'run_synthetic_capture_experiments_server.sh'),'run'],
                    cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
                records=[json.loads(line) for line in (campaign/'executed.jsonl').read_text().splitlines()]
                self.assertEqual(len(records),len({r['index'] for r in records}))
                self.assertTrue(all(r['gpu']==str(r['index']%2) for r in records))
                if fail:
                    self.assertNotEqual(result.returncode,0)
                    self.assertNotIn(3,{r['index'] for r in records})
                else:
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertEqual({r['index'] for r in records},{0,1,2,3})


if __name__=='__main__':unittest.main()
