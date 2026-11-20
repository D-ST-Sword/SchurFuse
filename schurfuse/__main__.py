"""Train and evaluate from prepared, aligned feature archives."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from . import SchurFuse
from .core import metrics

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    fit=sub.add_parser("train")
    fit.add_argument("--train",type=Path,required=True)
    fit.add_argument("--dataset",choices=("mustard","mustardpp","urfunny","sims"),required=True)
    fit.add_argument("--seed",type=int,default=42)
    fit.add_argument("--device",default="cpu")
    fit.add_argument("--output",type=Path,required=True)
    evaluate=sub.add_parser("evaluate")
    evaluate.add_argument("--data",type=Path,required=True)
    evaluate.add_argument("--checkpoint",type=Path,required=True)
    evaluate.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=2):
        if args.command=="train":
            model=SchurFuse(args.dataset,args.seed,args.device).fit(load(args.train))
            args.output.parent.mkdir(parents=True,exist_ok=True)
            joblib.dump(model,args.output,compress=3)
            print(json.dumps(model.calibration_status_,indent=2))
        else:
            model=joblib.load(args.checkpoint)
            data=load(args.data);obs=model.observations(data);pred=model.predict_scores(obs)
            args.output.mkdir(parents=True,exist_ok=True)
            result=metrics(data["target"],pred,model.dataset)
            (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
            np.savez_compressed(args.output/"predictions.npz",prediction=pred,
                                target=data["target"],ids=data["ids"],observations=obs)
            print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
