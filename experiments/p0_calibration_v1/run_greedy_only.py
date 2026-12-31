#!/usr/bin/env python3
"""Run one resumable Partition Greedy measurement per matrix."""
import argparse,csv,os,re,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

F=r"([0-9]+(?:\.[0-9]+)?)"
PATS={
 "symbolic_ms":re.compile(r"wall_clock symbolic_total_ms="+F),
 "pipeline_ms":re.compile(r"wall_clock pipeline_total_ms="+F),
 "preprocess_s":re.compile(r"the preprocess time is "+F+r" s"),
 "numerical_s":re.compile(r"the numerical time is "+F+r" s"),
 "residual":re.compile(r"error is\s+([+\-0-9.eE]+|inf|nan)",re.I),
 "partition":re.compile(r"partition greedy v1: algorithm=(\S+) P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build="+F+r" ms search="+F+r" ms predicted="+F+r" ms"),
}
FIELDS=("matrix","matrix_path","configuration","gpu_model","gpu_label","warmups","repeat","returncode","timed_out","process_wall_s","symbolic_ms","preprocess_s","numerical_s","pipeline_ms","residual","algorithm","p","max_num","base_blocks","selected_blocks","candidates","build_ms","search_ms","predicted_ms","log","finished_at_utc")

def atomic(path,rows):
 tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 tmp.replace(path)

def main():
 q=argparse.ArgumentParser();q.add_argument('--matrices',required=True);q.add_argument('--binary',required=True);q.add_argument('--output',required=True);q.add_argument('--include',nargs='+',required=True);q.add_argument('--timeout',type=float,default=1800);q.add_argument('--threads',type=int,default=8);q.add_argument('--resume',action='store_true');a=q.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);runs=out/'runs.csv';rows=list(csv.DictReader(runs.open())) if a.resume and runs.exists() else [];done={r['matrix'] for r in rows if r['returncode']=='0'}
 mats={p.stem:p for p in Path(a.matrices).glob('*.mtx')};jobs=[mats[n] for n in a.include if n in mats]
 for i,m in enumerate(jobs,1):
  if m.stem in done:continue
  print(f'[{i}/{len(jobs)}] {m.stem} greedy',flush=True);log=out/'logs'/m.stem/'greedy.log';log.parent.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='greedy',PANGULU_PARTITION_CPU_THREADS=str(a.threads));start=time.monotonic();timed=False
  try:z=subprocess.run([str(Path(a.binary).resolve()),str(m.resolve())],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=a.timeout);text,rc=z.stdout,z.returncode
  except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124;timed=True
  elapsed=time.monotonic()-start;log.write_text(text)
  if rc==0 and any(x in text for x in ('cuda malloc error','Segmentation fault','restore the matrix error')):rc=125
  row={k:'' for k in FIELDS};row.update(matrix=m.stem,matrix_path=str(m.resolve()),configuration='partition_greedy',gpu_model='NVIDIA RTX PRO 6000 Blackwell Server Edition',gpu_label='RTX_PRO_6000_BLACKWELL_SERVER_EDITION',warmups=0,repeat=1,returncode=rc,timed_out=int(timed),process_wall_s=elapsed,log=str(log),finished_at_utc=datetime.now(timezone.utc).isoformat())
  for k in ('symbolic_ms','preprocess_s','numerical_s','pipeline_ms','residual'):
   z=PATS[k].search(text);row[k]=z.group(1) if z else ''
  z=PATS['partition'].search(text)
  if z:row.update(algorithm=z.group(1),p=z.group(2),max_num=z.group(3),base_blocks=z.group(4),selected_blocks=z.group(5),candidates=z.group(6),build_ms=z.group(7),search_ms=z.group(8),predicted_ms=z.group(9))
  rows.append(row);atomic(runs,rows)
 print('complete',flush=True)

if __name__=='__main__':main()
