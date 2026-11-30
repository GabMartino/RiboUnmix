"""Offline Slurm integration tests; no allocations or scientific runs."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import campaign_slurm as c


class CampaignSlurmTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='campaign slurm ')
        self.root=Path(self.temp.name)
        self.tasks=[]
        for i in range(5):
            config=self.root/f'config {i}.yaml'; config.write_text('data:\n  num_workers: 0\n  predict_num_workers: 0\n')
            directory=self.root/f'task {i}'; directory.mkdir()
            self.tasks.append(dict(task_id=f'T{i}',config=str(config),config_sha256=c.digest(config),
                root=str(directory),command=['python','-u','main.py']))
        self.partition=self.root/'partition.json'; self.partition.write_text('{}')
        self.base=['submit','--campaign-root',str(self.root),'--max-new-trainings','2',
            '--task-ids','T4,T1','--approved-plan-hash','approved',
            '--approved-partition-manifest',str(self.partition)]

    def tearDown(self): self.temp.cleanup()

    def plan(self,*args): return {'plan_hash':'approved'},{'execution_tasks':self.tasks}

    def test_noncontiguous_mapping_and_exact_quoting(self):
        with patch.object(c,'load_plan',self.plan), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(c.main(self.base+['--dry-run']),0)
        path=next((self.root/'slurm_submissions').glob('*/mapping.json'))
        mapping=c.read(path)
        self.assertEqual([r['global_index'] for r in mapping['workers']],[4,1])
        self.assertEqual([r['array_index'] for r in mapping['workers']],[0,1])
        self.assertFalse(mapping['authorize_training'])
        import shlex
        cmd=shlex.split(next(x for x in output.getvalue().splitlines() if x.startswith('sbatch ')))
        self.assertEqual(cmd[-2],str(path)); self.assertEqual(cmd[-1],c.digest(path))
        self.assertFalse(list((self.root/'slurm_submissions').glob('*/submission.json')))

    def test_submit_authorization_dependencies_and_ids(self):
        calls=[]
        def run(argv,**kwargs):
            calls.append(argv); return subprocess.CompletedProcess(argv,0,f'{700+len(calls)}\n','')
        analysis=['--with-analysis','--analysis-partition','cpu','--analysis-cpus','2','--analysis-mem','8G','--analysis-time','00:20:00']
        with patch.object(c,'load_plan',self.plan),patch.object(c.subprocess,'run',run),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.main(self.base+['--submit',*analysis]),0)
        record=c.read(next((self.root/'slurm_submissions').glob('*/submission.json')))
        self.assertEqual(record['workers'],[{'task_id':'T4','job_id':'701_0'},{'task_id':'T1','job_id':'701_1'}])
        self.assertIn('afterok:701',calls[1]); self.assertTrue(c.read(record['mapping'])['authorize_training'])
        self.assertNotIn('--gres',calls[1]); self.assertNotIn('--dry-run',calls[0])

    def test_univie_submission_resources_and_dependency(self):
        calls=[]
        def run(argv,**kwargs):
            calls.append(argv); return subprocess.CompletedProcess(argv,0,f'{800+len(calls)}\n','')
        with patch.object(c,'load_plan',self.plan),patch.object(c.subprocess,'run',run),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.main(self.base+['--site','univie','--submit','--with-analysis']),0)
        for command in calls:
            self.assertIn('p_csunivie_gres',command)
            self.assertIn('dgx1',command)
            self.assertNotIn('--account',command); self.assertNotIn('--qos',command)
            self.assertNotIn('boost_usr_prod',command)
        self.assertIn(str(c.ROOT/'run_reproducibility_reference_campaign_mapped_univie.slurm'),calls[0])
        self.assertIn(str(c.ROOT/'analyses/launchers/analyze_reproducibility_reference_campaign_mapped_univie.slurm'),calls[1])
        self.assertIn('afterok:801',calls[1]); self.assertNotIn('--gres',calls[1])
        self.assertIn('1-00:00:00',calls[1])

    def test_univie_explicit_overrides_preserved(self):
        args=c.parser().parse_args(self.base+['--dry-run','--site','univie','--partition','custom',
            '--account','explicit','--qos','explicit-qos','--analysis-time','00:10:00'])
        c.site_defaults(args)
        self.assertEqual(args.partition,'custom'); self.assertEqual(args.analysis_time,'00:10:00')
        self.assertIn('explicit',c.resource_args(args)); self.assertIn('explicit-qos',c.resource_args(args))

    def test_submit_failure_nonzero_and_uncertain_record(self):
        with patch.object(c,'load_plan',self.plan),patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],9,'','submission failure')),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(c.main(self.base+['--submit']),2)
        record=c.read(next((self.root/'slurm_submissions').glob('*/submission.json')))
        self.assertTrue(record['submission_uncertain'])

    def test_active_jobs_not_duplicated(self):
        directory=self.root/'old'; directory.mkdir()
        c.atomic_json(directory/'submission.json',{'workers':[{'task_id':'T4','job_id':'10_3'}]})
        with patch.object(c,'scheduler_state',return_value='RUNNING'):
            todo,deps,states=c.reconcile(c.choose(self.tasks,'T4,T1',2),self.root,True)
        self.assertEqual([r['task']['task_id'] for r in todo],['T1']); self.assertEqual(deps,['10_3'])

    def test_export_only_classification(self):
        task=self.tasks[1]
        c.atomic_json(Path(task['root'])/'execution_status.json',{'status':'failed','attempts':[{'exit_code':0}]})
        rows,_,_=c.reconcile(c.choose(self.tasks,'T1',1),self.root,True)
        self.assertEqual(rows[0]['action'],'export')

    def test_imports_preserve_cuda_visibility(self):
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-scheduler-uuid'}):
            importlib.import_module('Utils.campaign_training')
            importlib.import_module('Utils.reference_campaign')
            importlib.import_module('run_reproducibility_reference_campaign')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'GPU-scheduler-uuid')

    def test_dry_mapping_worker_refuses(self):
        with patch.object(c,'verified_mapping',return_value={'authorize_training':False}):
            with self.assertRaisesRegex(ValueError,'Dry-run'): c.worker(type('A',(),{})())

    def test_smoke_does_not_record_scientific_completion(self):
        args=[x for x in self.base]; args[args.index('T4,T1')]='T4'
        with patch.object(c,'load_plan',self.plan),patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'900\n','')),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.main(args+['--submit','--smoke']),0)
        with patch.object(c,'scheduler_state',side_effect=AssertionError('Smoke cannot occupy scientific task')):
            todo,_,_=c.reconcile(c.choose(self.tasks,'T4',1),self.root/'slurm_submissions',False)
        self.assertEqual(len(todo),1)

    def test_shell_srun_exact_worker_and_exit(self):
        project=c.ROOT
        venv=self.root/'venv'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        python=venv/'bin/python'; python.write_text('#!/bin/bash\nexit 0\n'); python.chmod(0o755)
        bin_dir=self.root/'bin'; bin_dir.mkdir()
        srun=bin_dir/'srun'
        srun.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_CAPTURE"\nexit 17\n'); srun.chmod(0o755)
        capture=self.root/'argv'
        module=bin_dir/'module'
        module.write_text('#!/bin/bash\nexit 99\n'); module.chmod(0o755)
        env=dict(os.environ,SLURM_ARRAY_TASK_ID='1',CUDA_VISIBLE_DEVICES='GPU-uuid',
                 PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],ARGV_CAPTURE=str(capture))
        for script in ('run_reproducibility_reference_campaign.slurm','run_reproducibility_reference_campaign_mapped_univie.slurm'):
            with self.subTest(script=script):
                script_env=dict(env)
                if script == 'run_reproducibility_reference_campaign.slurm': script_env['LOAD_PYTHON_MODULE']='0'
                result=subprocess.run(['bash',str(project/script),str(project),str(venv),'/mapping with spaces.json','hash'],env=script_env)
                self.assertEqual(result.returncode,17)
                argv=capture.read_text().splitlines()
                self.assertIn('worker',argv); self.assertIn('/mapping with spaces.json',argv)
                self.assertEqual(argv[-2:],['--array-index','1']); self.assertNotIn('prepare',argv)

    def test_univie_submit_uses_venv_without_missing_module(self):
        project=c.ROOT
        venv=self.root/'venv'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        python=venv/'bin/python'; python.write_text('#!/bin/bash\nexit 0\n'); python.chmod(0o755)
        bin_dir=self.root/'bin'; bin_dir.mkdir()
        module=bin_dir/'module'; module.write_text('#!/bin/bash\nexit 99\n'); module.chmod(0o755)
        result=subprocess.run(['bash',str(project/'submit_reproducibility_reference_campaign_mapped_univie.sh'),'--help'],
            env=dict(os.environ,UNIVIE_VENV_PATH=str(venv),PATH=str(bin_dir)+os.pathsep+os.environ['PATH']))
        self.assertEqual(result.returncode,0)

    def test_univie_active_environment_is_used(self):
        venv=self.root/'queuing_ribo_venv'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        python=venv/'bin/python'
        python.write_text('#!/bin/bash\nexit 0\n'); python.chmod(0o755)
        env=dict(os.environ,VIRTUAL_ENV=str(venv),LOAD_PYTHON_MODULE='0')
        env.pop('UNIVIE_VENV_PATH',None)
        result=subprocess.run(['bash',str(c.ROOT/'submit_reproducibility_reference_campaign_mapped_univie.sh'),'--help'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(f'Campaign Python: {venv}/bin/python',result.stderr)

    def test_univie_activation_precedes_python_and_survives_srun(self):
        venv=self.root/'venv'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text('export TEST_CAMPAIGN_ACTIVATED=1\n')
        python=venv/'bin/python'
        python.write_text('#!/bin/bash\n'
            '[[ "${TEST_CAMPAIGN_ACTIVATED:-}" == 1 ]] || exit 61\n'
            'if [[ "${1:-}" == --version ]]; then echo "Python activation test"; exit 0; fi\n'
            'printf "%s\\n" "$@" > "$ARGV_CAPTURE"\n')
        python.chmod(0o755)
        bin_dir=self.root/'bin'; bin_dir.mkdir()
        srun=bin_dir/'srun'
        srun.write_text('#!/bin/bash\n'
            'while [[ "${1:-}" == --* ]]; do shift; done\n'
            'exec "$@"\n')
        srun.chmod(0o755)
        env=dict(os.environ,UNIVIE_VENV_PATH=str(venv),LOAD_PYTHON_MODULE='0',
            PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],SLURM_ARRAY_TASK_ID='0',
            ARGV_CAPTURE=str(self.root/'argv'))
        env.pop('TEST_CAMPAIGN_ACTIVATED',None)
        scripts=(('submit_reproducibility_reference_campaign_mapped_univie.sh',['--help'],'submit'),
            ('run_reproducibility_reference_campaign_mapped_univie.slurm',
             [str(c.ROOT),str(venv),'/mapping.json','hash'],'worker'),
            ('analyses/launchers/analyze_reproducibility_reference_campaign_mapped_univie.slurm',
             [str(c.ROOT),str(venv),'/mapping.json','hash'],'analyze'))
        for script,arguments,stage in scripts:
            with self.subTest(script=script):
                result=subprocess.run(['bash',str(c.ROOT/script),*arguments],env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn(stage,(self.root/'argv').read_text().splitlines())

    def test_univie_broken_explicit_environment_is_not_replaced(self):
        venv=self.root/'broken'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        (venv/'bin/python').symlink_to(self.root/'unavailable_base_python')
        result=subprocess.run(['bash',str(c.ROOT/'submit_reproducibility_reference_campaign_mapped_univie.sh'),'--help'],
            env=dict(os.environ,UNIVIE_VENV_PATH=str(venv),LOAD_PYTHON_MODULE='0'),capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('Broken Python symlink',result.stderr)

    def test_univie_broken_chain_reports_base_interpreter(self):
        venv=self.root/'broken'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        (venv/'bin/python').symlink_to('python3')
        target=self.root/'unavailable_base_python'
        (venv/'bin/python3').symlink_to(target)
        (venv/'pyvenv.cfg').write_text(f'home = {target.parent}\nexecutable = {target}\nversion = 3.11.9\n')
        result=subprocess.run(['bash',str(c.ROOT/'submit_reproducibility_reference_campaign_mapped_univie.sh'),'--help'],
            env=dict(os.environ,UNIVIE_VENV_PATH=str(venv),LOAD_PYTHON_MODULE='0'),capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn(f'Next link: {venv}/bin/python3 -> {target}',result.stderr)
        self.assertIn(f'executable = {target}',result.stderr)
        self.assertIn('Venv activation has completed',result.stderr)

    def test_compute_controller_forwards_mode_and_preserves_failure(self):
        project=self.root/'project'; project.mkdir()
        stub=project/'submit_reproducibility_reference_campaign_mapped_univie.sh'
        stub.write_text('#!/bin/bash\n'
            '[[ "$LOAD_PYTHON_MODULE" == 1 && "$PYTHON_MODULE" == python/3.11 ]] || exit 99\n'
            'printf "%s\\n" "$@" > "$ARGV_CAPTURE"\nexit 17\n')
        capture=self.root/'argv'
        env=dict(os.environ,PROJECT_DIR=str(project),ARGV_CAPTURE=str(capture))
        for key in ('LOAD_PYTHON_MODULE','PYTHON_MODULE'): env.pop(key,None)
        for mode in ('--dry-run','--submit'):
            with self.subTest(mode=mode):
                args=['--campaign-root','/campaign with spaces','--max-new-trainings','8','--with-analysis',mode]
                result=subprocess.run(['bash',str(c.ROOT/'submit_reproducibility_reference_campaign_from_compute_univie.slurm'),*args],
                    env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,17,result.stderr)
                self.assertEqual(capture.read_text().splitlines(),args)

    def test_compute_controller_requires_explicit_mode(self):
        script=c.ROOT/'submit_reproducibility_reference_campaign_from_compute_univie.slurm'
        for args in ([],['--dry-run','--submit']):
            with self.subTest(args=args):
                result=subprocess.run(['bash',str(script),*args],capture_output=True,text=True)
                self.assertEqual(result.returncode,2)

    def test_univie_requested_module_loads_before_python_check(self):
        venv=self.root/'venv'; (venv/'bin').mkdir(parents=True)
        (venv/'bin/activate').write_text(':\n')
        target=self.root/'module_python'
        target.write_text('#!/bin/bash\nexit 0\n'); target.chmod(0o755)
        (venv/'bin/python').symlink_to(self.root/'module_loaded_python')
        bin_dir=self.root/'bin'; bin_dir.mkdir()
        module=bin_dir/'module'
        module.write_text('#!/bin/bash\nln -s "$TEST_MODULE_PYTHON" "$TEST_LOADED_PYTHON"\n')
        module.chmod(0o755)
        env=dict(os.environ,UNIVIE_VENV_PATH=str(venv),LOAD_PYTHON_MODULE='1',PYTHON_MODULE='verified-test-python',
            TEST_MODULE_PYTHON=str(target),TEST_LOADED_PYTHON=str(self.root/'module_loaded_python'),
            PATH=str(bin_dir)+os.pathsep+os.environ['PATH'])
        result=subprocess.run(['bash',str(c.ROOT/'submit_reproducibility_reference_campaign_mapped_univie.sh'),'--help'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_unknown_scheduler_state_stops(self):
        with patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'','')):
            with self.assertRaisesRegex(ValueError,'unresolved'): c.scheduler_state('100_0')

    def test_accounting_uses_array_identity_not_raw_job_id(self):
        replies=[subprocess.CompletedProcess([],0,'',''),subprocess.CompletedProcess([],0,'100_7|FAILED\n100_7.batch|FAILED\n','')]
        with patch.object(c.subprocess,'run',side_effect=replies) as run:
            self.assertEqual(c.scheduler_state('100_7'),'FAILED')
        self.assertIn('--format=JobID%64,State%40',run.call_args.args[0])

    def test_post_fit_export_failure_not_retrained(self):
        log=self.root/'attempt.log'
        log.write_text('epoch output\nLoading best_val_loss checkpoint for prediction: /best.ckpt\nexport failed\n')
        self.assertTrue(c.training_finished({'attempts':[{'exit_code':1,'log':str(log)}]}))
        log.write_text('epoch=100 checkpoint saved\n')
        self.assertFalse(c.training_finished({'attempts':[{'exit_code':1,'log':str(log)}]}))

    def test_worker_propagates_production_code(self):
        import torch
        import Utils.campaign_training as training
        task=self.tasks[0]
        Path(task['config']).write_text('trainer:\n  devices: [0]\ndata:\n  num_workers: 0\n')
        (self.root/'logs').mkdir()
        mapping=dict(authorize_training=True,workers=[dict(task=task,action='train')],plan_hash='x',smoke=False,resume=False)
        def fail(*args,**kwargs):
            c.atomic_json(Path(task['root'])/'execution_status.json',{'attempts':[{'exit_code':23}]})
            raise RuntimeError('production exited 23')
        args=type('A',(),dict(array_index=0,mapping=self.root/'mapping.json'))()
        with patch.object(c,'verified_mapping',return_value=mapping),patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'device_count',return_value=1),patch.object(torch.cuda,'get_device_name',return_value='mock GPU'),patch.object(training,'run_task',side_effect=fail),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(c.ChildFailure) as result: c.worker(args)
        self.assertEqual(result.exception.code,23)


if __name__=='__main__': unittest.main()
