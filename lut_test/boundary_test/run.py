from common import *
import argparse,time
def main():
    p=argparse.ArgumentParser(description="Stages 0..2 only, isolated boundary experiments")
    p.add_argument("--stage",choices=["0","1","2","all"],default="all")
    args=p.parse_args();begin=time.perf_counter()
    begin_workspace()
    if args.stage in ("0","all"):
        import stage0;stage0.run()
    elif not (ROOT/"stage0/status.json").exists():raise SystemExit("Run stage 0 first")
    if args.stage in ("1","all"):
        import stage1;stage1.run()
    if args.stage in ("2","all"):
        import stage2;stage2.run()
        import reporting;reporting.run()
    write("integrity.json",protect())
    print("Completed requested stages in",round(time.perf_counter()-begin,2),"seconds",flush=True)
if __name__=="__main__":main()
