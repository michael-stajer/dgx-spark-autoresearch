#!/usr/bin/env python3
"""Exercise cap validation and kill a real sleeping child through the public runner."""
import json,os,pathlib,subprocess,sys,time
root=pathlib.Path(__file__).resolve().parent.parent
runner=root/'scripts/run_test_cycle.sh'
for cap in ['0','301','0001','-1','99999999999999999999999999']:
 p=subprocess.run(['bash',str(runner),'--spark-command',sys.executable,'-c','pass'],env={**os.environ,'MAX_CYCLE_SECONDS':cap},capture_output=True)
 assert p.returncode==2,(cap,p.returncode)
for script,expected in [('pass',0),('raise SystemExit(7)',7),('import time; time.sleep(10)',124)]:
 start=time.monotonic()
 p=subprocess.run(['bash',str(runner),'--spark-command',sys.executable,'-c',script],env={**os.environ,'MAX_CYCLE_SECONDS':'4'},capture_output=True,text=True)
 assert p.returncode==expected,(p.returncode,p.stdout,p.stderr)
 assert time.monotonic()-start<4.5
 receipt=json.loads(p.stdout.splitlines()[-1]);assert receipt['exit_code']==expected
 assert receipt['timed_out']==(expected==124)
p=subprocess.Popen(['bash',str(runner),'--spark-command',sys.executable,'-c','import time; time.sleep(30)'],env={**os.environ,'MAX_CYCLE_SECONDS':'30'},stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
time.sleep(.15);p.terminate();stdout,stderr=p.communicate(timeout=3)
assert p.returncode==143,(p.returncode,stdout,stderr)
assert json.loads(stdout.splitlines()[-1])['exit_code']==143
print('cycle cap, failure propagation, signal cleanup and real-child timeout passed')
