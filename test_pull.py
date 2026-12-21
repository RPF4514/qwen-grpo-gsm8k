import tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
from pull import pull
with tempfile.TemporaryDirectory() as d:
 out=Path(d)
 with patch('pull.subprocess.run',side_effect=subprocess.TimeoutExpired('ssh',120)) as call:
  try: pull('example','Qwen-transfer.tgz','0'*64,out)
  except subprocess.TimeoutExpired: pass
  else: raise AssertionError('expected timeout')
  assert call.call_count==3 and not list(out.iterdir())
 print('PASS: simulated SSH timeout, three attempts, no partial backup or receipt')
