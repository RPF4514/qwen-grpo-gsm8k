import sys,hashlib,tarfile,gzip,subprocess
from pathlib import Path
p=Path(sys.argv[1])
if p.name not in {'Qwen-'+n+'.tgz' for n in ['transfer','sft','grpo','formal','A','B']}: sys.exit('Unexpected archive name')
digest=hashlib.sha256(p.read_bytes()).hexdigest()
if digest!=sys.argv[2]: sys.exit('SHA256 mismatch')
with gzip.open(p) as g:
 while g.read(1048576): pass
if p.name=='Qwen-transfer.tgz':
 with tarfile.open(p) as f:
  if len(f.extractfile('probe.bin').read())!=16777216: sys.exit('Incomplete test file')
else:
 subprocess.run([sys.executable,str(Path(__file__).with_name('verify_qwen.py')),str(p)],check=True)
print('Verified',p.name,digest)
if p.name in ('Qwen-transfer.tgz','Qwen-grpo.tgz','Qwen-formal.tgz','Qwen-B.tgz'):
 print('Remote receipt command after verification:')
 print('echo '+digest+' > '+p.name+'.local-ok')
