"""CPU reproduction of the recorded campaigns, with outputs in a fresh folder."""
from pathlib import Path
import argparse,datetime,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parent

def command(script,*args):
    subprocess.run([sys.executable,str(script),*map(str,args)],check=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['analysis','full'],default='analysis')
    a=ap.parse_args()
    if a.mode=='analysis':
        command(ROOT/'analyze_campaigns.py')
        command(ROOT/'build_manuscript_results.py')
        return
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest=ROOT/'replications'/stamp;dest.mkdir(parents=True,exist_ok=False)
    for file in ROOT.glob('*.py'):shutil.copy2(file,dest/file.name)
    shutil.copytree(ROOT/'data',dest/'data')
    (dest/'paper').mkdir()
    jobs=[('residual_evidence.py',['--name','residual_confirmation','--seeds',*range(600,640)]),
          ('residual_language.py',['--name','residual_language_confirmation','--corpus','melville_moby_dick.txt','--seeds',*range(500,520)]),
          ('occupancy_evidence.py',['--name','occupancy_confirmation','--seeds',*range(1200,1240)]),
          ('occupancy_language.py',['--name','occupancy_language_confirmation','--corpus','bryant_stories.txt','--seeds',*range(1300,1320)]),
          ('strong_reference_controls.py',['--name','strong_controls_confirmation','--seeds',*range(3100,3140)]),
          ('contextual_reference_controls.py',['--name','contextual_controls_confirmation','--seeds',*range(4000,4040)]),
          ('escrow_reference_controls.py',['--name','escrow_controls','--seeds',*range(4000,4040)]),
          ('smollm_adapter.py',['--name','smollm_confirmation','--seeds',*range(2100,2120)]),
          ('escrow_pilot_reanalysis.py',[]),('smollm_escrow_audit.py',[]),('sequence_probability_check.py',[]),
          ('residual_estimator_checks.py',[]),('occupancy_estimator_checks.py',[]),('tail_clock.py',[])]
    print('Fresh reproduction directory:',dest,flush=True)
    for script,args in jobs:command(dest/script,*args)
    command(dest/'analyze_campaigns.py')
    command(dest/'build_manuscript_results.py')
    print('Completed:',dest,flush=True)

if __name__=='__main__':main()
