"""Local only. Use an existing SSH alias with a verified server host key."""
import argparse,os,re,subprocess,sys,tempfile
from pathlib import Path
def pull(host,name,expected,out,timeout=120):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',host): raise ValueError('Use SSH alias')
    if not re.fullmatch('Qwen-(transfer|sft|grpo|formal|A|B)[.]tgz',name): raise ValueError('Unknown artifact')
    if not re.fullmatch('[a-f0-9]{64}',expected): raise ValueError('Invalid SHA256')
    out.mkdir(parents=True,exist_ok=True)
    target=out/name
    if target.exists(): raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        part=Path(tmp)/name
        for i in range(3):
            with part.open('wb') as f:
                try:
                    subprocess.run(['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=10','-oServerAliveInterval=10','-oServerAliveCountMax=2','-oForwardAgent=no','-oClearAllForwardings=yes',host,'cat /root/p2/'+name],stdout=f,timeout=timeout,check=True)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                    if i==2: raise
                    continue
            verified=subprocess.run([sys.executable,str(Path(__file__).with_name('check_local.py')),str(part),expected],capture_output=True,text=True,timeout=60)
            if verified.returncode:
                if i==2: raise RuntimeError(verified.stdout+verified.stderr)
                continue
            os.link(part,target)
            print(target)
            print(verified.stdout)
            return
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['host','name','sha256']:p.add_argument(k)
    p.add_argument('--out',type=Path,default=Path('verified'))
    a=p.parse_args()
    pull(a.host,a.name,a.sha256,a.out)
