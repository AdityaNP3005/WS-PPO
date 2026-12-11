import os,sys,json,tempfile,subprocess
from pathlib import Path

if len(sys.argv)>1:
    repo,case,fixture=sys.argv[1:]
    sys.path.insert(0,repo)
    import rl_env.project_config as paths
    paths.ASSETS_ROOT=str(Path(repo)/'assets')
    from evaluation.checkpoint_assets import bootstrap_training_assets,restore_object_env,resolve_vecnormalize_path,require_detector
    fixture=Path(fixture);checkpoint=fixture/'model.zip'
    keys=['OBJECT_USD','OBJECT_USD_SCALE','OBJECT_CYL_HEIGHT_M','CYLINDER_FLOOR_Z_M','YOLO_MODEL_PATH']
    for key in keys:os.environ[key]=''
    expected=str(Path(repo)/'assets/usd/object.usd')
    detector=str(Path(repo)/'assets/yolo/weights/best.pt')
    sys.argv=['train_ur10e.py','--checkpoint',str(checkpoint)]
    if case=='explicit':
        os.environ.update(OBJECT_USD=str(Path(repo)/'assets/usd/stage_1.usd'),YOLO_MODEL_PATH=str(Path(repo)/'assets/yolo/weights/best.pt'),OBJECT_USD_SCALE='2',OBJECT_CYL_HEIGHT_M='.2',CYLINDER_FLOOR_Z_M='.3')
        expected=os.environ['OBJECT_USD'];detector=os.environ['YOLO_MODEL_PATH']
    elif case=='cylinder':
        os.environ.update(OBJECT_USD='',YOLO_MODEL_PATH=str(Path(repo)/'assets/yolo/weights/best.pt'),OBJECT_USD_SCALE='1',OBJECT_CYL_HEIGHT_M='.1',CYLINDER_FLOOR_Z_M='0')
        expected='';detector=os.environ['YOLO_MODEL_PATH']
    elif case=='configured':
        sys.argv=['train_ur10e.py'];bootstrap_training_assets(str(checkpoint))
    elif case=='fresh':
        sys.argv=['train_ur10e.py'];expected='';detector=str(Path(repo)/'assets/yolo/weights/best.pt')
    import config
    from config.task import OBJECT_USD,OBJECT_USD_SCALE,OBJECT_CYL_HEIGHT_M,CYLINDER_FLOOR_Z_M
    assert OBJECT_USD==expected,(case,OBJECT_USD,expected)
    resolved=require_detector(os.environ.get('YOLO_MODEL_PATH') or config.YOLO_DEFAULTS['model_path'])
    assert resolved==detector,(case,resolved,detector)
    config.experiment.assert_object_yolo_consistent(OBJECT_USD,resolved)
    if case in ['blank','configured']:assert (OBJECT_USD_SCALE,OBJECT_CYL_HEIGHT_M,CYLINDER_FLOOR_Z_M)==(1.5,.15,0.)
    if case=='blank':
        try:require_detector(str(fixture/'missing.pt'))
        except FileNotFoundError:pass
        else:raise AssertionError('Missing detector fell back')
        # Since refactor B6 (11 Dec 2026) the guard knows only the paper cylinder: another detector must be refused.
        config.experiment.assert_object_yolo_consistent('',str(Path(repo)/'assets/yolo/weights/best.pt'))
        try:config.experiment.assert_object_yolo_consistent('',str(Path(repo)/'assets/yolo/weights/another_detector.pt'))
        except SystemExit:pass
        else:raise AssertionError('Mismatched detector accepted')
        root=fixture/'vecnormalize.pkl';root.write_bytes(b'final stats')
        pair=fixture/'model_16_steps_vecnormalize.pkl';pair.write_bytes(b'periodic stats')
        assert resolve_vecnormalize_path(fixture/'model_16_steps.zip')==str(pair)
        pair.unlink()
        try:resolve_vecnormalize_path(fixture/'model_16_steps.zip')
        except FileNotFoundError:pass
        else:raise AssertionError('Periodic used final stats')
        old=fixture/'model_16_stepsvecnormalize_pkl';old.write_bytes(b'legacy pair')
        assert resolve_vecnormalize_path(fixture/'model_16_stepszip.zip')==str(old)
        old.unlink()
        stock=fixture/'model_vecnormalize_16_steps.pkl';stock.write_bytes(b'stock pair')
        assert resolve_vecnormalize_path(fixture/'model_16_steps.zip')==str(stock)
        assert resolve_vecnormalize_path(checkpoint)==str(root)
    print('PASS',Path(repo).name,case,flush=True)
else:
    for project in [Path(__file__).resolve().parents[1]]:
        repo=str(project)
        with tempfile.TemporaryDirectory() as directory:
            fixture=Path(directory);(fixture/'params').mkdir()
            (fixture/'params/agent.yaml').write_text('reward_error_source: gt\nobject_usd: /unsobs_stage2/assets/usd/object.usd\nobject_usd_scale: 1.5\nobject_cyl_height_m: 0.15\ncylinder_floor_z_m: 0.0\nyolo_model_path: /unsobs_stage2/assets/yolo/weights/best.pt\nlegacy_tuple: !!python/tuple [1, 2]\n')
            for case in ['blank','explicit','cylinder','configured','fresh']:
                subprocess.run([sys.executable,__file__,repo,case,directory],check=True)
            text=(fixture/'params/agent.yaml').read_text()
            (fixture/'params/agent.yaml').write_text(text.replace('reward_error_source: gt\n',''))
            vision=subprocess.run([sys.executable,__file__,repo,'blank',directory],capture_output=True,text=True)
            assert vision.returncode!=0 and 'Vision-reward checkpoints are unsupported' in vision.stderr, vision.stderr[-300:]
            (fixture/'params/agent.yaml').write_text(text)
            print('PASS',Path(repo).name,'vision checkpoint rejected',flush=True)
