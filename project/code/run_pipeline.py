"""Sequential experiment runner; never silently reruns completed experiments.
Usage: python run_pipeline.py --phase basic|selection|additional|all
"""
import argparse, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def run(args):
    print("$", " ".join(map(str,args)), flush=True)
    subprocess.run(args,cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["basic","selection","additional","all"],default="all")
    args=p.parse_args()
    run([sys.executable,str(ROOT/"prepare_data.py")])
    if args.phase in ("basic","all"):
        for method in ("full_100","random","shortest","longest"):
            output=ROOT/"results"/"epochs_10"/method/"42"/"summary.json"
            if not output.exists():
                run([sys.executable,str(ROOT/"train.py"),"--method",method,"--epochs","10"] )
    if args.phase in ("selection","all"):
        run([sys.executable,str(ROOT/"data_report.py")])
        # run_remaining.py requires completed 'longest' run.
        run([sys.executable,str(ROOT/"run_remaining.py")])
    if args.phase in ("additional","all"):
        run([sys.executable,str(ROOT/"run_additional.py")])
    run([sys.executable,str(ROOT/"analyze_results.py")])

if __name__=="__main__":
    main()
