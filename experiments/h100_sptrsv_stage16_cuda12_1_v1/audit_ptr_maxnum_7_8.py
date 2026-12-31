#!/usr/bin/env python3
"""Recover deterministic ptr plans for the M=7 versus M=8 targeted audit."""
import csv, os, re, subprocess, time
from pathlib import Path
ROOT=Path('/output/Partition')
PARENT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
OUT=PARENT/'repeat10_unified_max_num2_8'/'ptr_audit_m7_m8'
means=list(csv.DictReader((PARENT/'repeat10_unified_max_num2_8/mean10_max_num2_8.csv').open()))
paths={r['matrix']:Path(r['matrix_path']) for r in csv.DictReader((PARENT/'repeat10_interleaved/measurements.csv').open())}
names=list(dict.fromkeys(r['matrix'] for r in means))
env0=os.environ.copy();env0['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
env0.update(PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_V42_FAST_FEATURES='1',PANGULU_PARTITION_V42_BATCH='1',PANGULU_PARTITION_SORTED_PANEL_FAST='1',PANGULU_PARTITION_V42_PANEL_BATCH='0',PANGULU_PARTITION_SYMMETRY_REUSE='1',PANGULU_PARTITION_SORTED_PANEL_CURSOR='1',PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
OUT.mkdir(parents=True,exist_ok=True);summary=OUT/'ptr_summary.csv'
rows=list(csv.DictReader(summary.open())) if summary.exists() else []
done={(r['matrix'],int(r['MAX_NUM'])) for r in rows if r['status']=='OK'}
for name in names:
 for m in (7,8):
  if (name,m) in done:continue
  d=OUT/name;d.mkdir(parents=True,exist_ok=True);audit=d/f'max_num_{m}_ptr.csv';log=d/f'max_num_{m}.log'
  env=env0.copy();env['PANGULU_PARTITION_PTR_AUDIT']=str(audit)
  print(name,m,flush=True);t=time.monotonic()
  for attempt in range(1,4):
   p=subprocess.run([str(PARENT/'bin'/f'PanguLU_p2048_max_num_{m}'),'-F',str(paths[name])],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800)
   log.write_text(p.stdout)
   if p.returncode==0 and audit.exists():break
   print(f'retry {name} {m} attempt={attempt} returncode={p.returncode}',flush=True)
  if not audit.exists():raise RuntimeError(f'ptr audit missing after retries: {name} M={m}')
  ptr=[int(r['ptr']) for r in csv.DictReader(audit.open())];widths=[b-a for a,b in zip(ptr,ptr[1:])]
  q=re.search(r'base_blocks=(\d+) selected_blocks=(\d+).*predicted=([0-9.eE+-]+)',p.stdout)
  rows.append({'matrix':name,'MAX_NUM':m,'status':'OK' if p.returncode==0 else 'FAILED','ptr':' ; '.join(map(str,ptr)),'block_count':len(widths),'max_block_width':max(widths),'uses_16384':int(16384 in widths),'count_16384':widths.count(16384),'ptr_audit':str(audit),'log':str(log),'wall_s':time.monotonic()-t,'predicted_ms':q.group(3) if q else ''})
  with summary.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
