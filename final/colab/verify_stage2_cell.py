# 第二階段：我加上去的部分，從「改寫」開始整條重跑（約 1.5 小時）。請在第一階段四格都跑完之後執行。
# Stage 2: rebuild llama.cpp, rewrite with the three larger models, four rankers, score tables, LoRA, re-ranking.
import os, sys, time, json, glob, shutil, subprocess, datetime, threading, psutil
import numpy as np, pandas as pd
assert os.path.exists(f'{REPO}/submissions/task1_final_finetuned.csv'), 'Run the cells above first'
STAMP = datetime.datetime.now().strftime('%m%d_%H%M')
DEST2 = f'{ROOT}/repro_task1/final_verify_stage2_{STAMP}'
os.makedirs(DEST2)
LOG2 = '/content/stage2.log'
open(LOG2, 'w').close()
rep = {'gpu': GPU, 'started': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'steps': {}}
peak2 = {'ram_gb': 0.0, 'gpu_mib': 0, 'stop': False}

def _watch2():
    while not peak2['stop']:
        m = psutil.virtual_memory()
        peak2['ram_gb'] = max(peak2['ram_gb'], (m.total - m.available) / 2**30)
        try:
            g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
            peak2['gpu_mib'] = max(peak2['gpu_mib'], int(g.split()[0]))
        except Exception:
            pass
        time.sleep(2)
threading.Thread(target=_watch2, daemon=True).start()

def save2():
    rep['ram_in_use_peak_gb'] = round(peak2['ram_gb'], 1)
    rep['gpu_memory_peak_gib'] = round(peak2['gpu_mib'] / 1024, 1)
    json.dump(rep, open(f'{DEST2}/stage2_summary.json', 'w'), indent=1, ensure_ascii=False)
    shutil.copy(LOG2, DEST2)

SHOW = ('[', '---', 'queries', 'same', 'mean', 'WARNING', 'DIFFERENT', 'Expected', 'Training', 'llama-server', 'version')
def sh(name, cmd):
    print(f'\n===== {name} =====', flush=True)
    t0 = time.time()
    with open(LOG2, 'a') as lf:
        lf.write(f'\n===== {name}: {cmd}\n')
        p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line)
            if line.startswith(SHOW):
                print(line.rstrip()[:200], flush=True)
        p.wait()
    rep['steps'][name] = {'exit_code': p.returncode, 'minutes': round((time.time() - t0) / 60, 1)}
    print(f'-> {name}: exit code {p.returncode}, {rep["steps"][name]["minutes"]} min', flush=True)
    save2()
    return p.returncode

def tail(n=40):
    print(''.join(open(LOG2).readlines()[-n:]))

def top10(path):
    return pd.read_csv(path, dtype=str).set_index('query_id').sound_ids.str.split()
def compare(a, b):
    x, y = top10(a), top10(b)
    return {'queries': len(x), 'same_order': int(sum(x[q] == y[q] for q in x.index)),
            'same_ten_clips': int(sum(set(x[q]) == set(y[q]) for q in x.index)),
            'mean_overlap_of_10': round(float(np.mean([len(set(x[q]) & set(y[q])) for q in x.index])), 2)}

# A. Put the results of stage 1 aside (nothing is deleted)
KEEP = f'{REPO}/cache/_stage1'
BIG = ['Qwen4_Q8_v2', 'Qwen38_Q8_v2', 'MuseGlimmer15_30B_Q8_low_v2']
if not os.path.isdir(KEEP):
    os.makedirs(f'{KEEP}/rewrites'); os.makedirs(f'{KEEP}/scores'); os.makedirs(f'{REPO}/submissions/stage1')
    for t in BIG:
        shutil.copy(f'{REPO}/cache/text/rewrites/{t}.json', f'{KEEP}/rewrites/')
    for f in glob.glob(f'{REPO}/cache/scores/*.npz'):
        shutil.move(f, f'{KEEP}/scores/')
    shutil.move(f'{REPO}/runs/task1_final', f'{REPO}/runs/task1_final_stage1')
    for f in glob.glob(f'{REPO}/submissions/task1_final_*.csv'):
        shutil.copy(f, f'{REPO}/submissions/stage1/')

# B. llama.cpp from source with the packaged script; if that fails, use the binary saved on 12/26
ok = True
if sh('build_llama', 'bash final/build_llama.sh') != 0 or not os.path.exists(f'{REPO}/cache/llama/llama-server'):
    saved = f'{ROOT}/repro_task1/llama-server-b13019'
    rep['llama'] = 'build failed; used the binary saved on Drive'
    print('build_llama.sh failed (see the log); trying the saved binary', flush=True)
    tail(15)
    if os.path.exists(saved):
        os.makedirs(f'{REPO}/cache/llama', exist_ok=True)
        shutil.copy(saved, f'{REPO}/cache/llama/llama-server'); os.chmod(f'{REPO}/cache/llama/llama-server', 0o755)
    else:
        ok = False; print('No saved binary either: stage 2 stops here.')
else:
    rep['llama'] = 'built from source by final/build_llama.sh'

# C. Three larger rewriters, text embeddings, four rankers and their average
if ok and sh('four_rewriters', 'uv run python -m final.four_rewriters') != 0:
    ok = False; tail()
if ok:
    same = {}
    for t in BIG:
        old, new = (json.load(open(p)) for p in (f'{KEEP}/rewrites/{t}.json', f'{REPO}/cache/text/rewrites/{t}.json'))
        same[t] = f'{sum(old.get(q) == new.get(q) for q in new)} of {len(new)} queries have the same rewrite as on 12/26'
        print(t, '->', same[t])
    rep['rewrites_vs_1226'] = same
    r = glob.glob(f'{REPO}/runs/open_comparison/*glimmer*/results.csv')
    if r:
        res = pd.read_csv(r[0]); shutil.copy(r[0], f'{DEST2}/four_rankers_results.csv')
        rep['four_rankers_train_ndcg'] = {m: round(float(s), 4) for m, s in zip(res.model, res.score)}
        print('training nDCG@10 (expected: average 0.3656):', rep['four_rankers_train_ndcg'])
    save2()

# D. Score tables from the new rewrites, LoRA fine-tuning, cross-encoder re-ranking, comparison
if ok and sh('run_final', 'bash final/run_final.sh') != 0:
    ok = False; tail()
if ok:
    for f in ('task1_final_finetuned', 'task1_final_finetuned_reranked'):
        new = f'{REPO}/submissions/{f}.csv'
        rep[f] = {'vs_submitted': compare(new, f'{REPO}/submissions/submitted/{f}.csv')}
        print(f, '-> vs the submitted file:', rep[f]['vs_submitted'])
    for part in ('finetune', 'rerank'):
        for line in open(f'{REPO}/runs/task1_final/{part}/tables.txt', encoding='utf8').read().splitlines():
            if 'avg4' in line or 'first20' in line or 'first stage' in line:
                print('  ', line[:150])
    try:   # are the rebuilt 7B score tables the same as the ones used for the submissions?
        a, b = np.load(f'{KEEP}/scores/base_7b.npz'), np.load(f'{REPO}/cache/scores/base_7b.npz')
        rep['base_7b_table_max_difference'] = float(max(np.abs(a[k] - b[k]).max() for k in ('train', 'test')))
        print('7B score table, largest difference from the 12/27 table:', rep['base_7b_table_max_difference'])
    except Exception as e:
        print('could not compare the 7B score tables:', type(e).__name__, e)
    shutil.copytree(f'{REPO}/runs/task1_final', f'{DEST2}/task1_final')
    for f in glob.glob(f'{REPO}/submissions/task1_*.csv'):
        shutil.copy(f, DEST2)

peak2['stop'] = True
rep['finished'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M'); rep['all_steps_ok'] = ok
save2()
print('\n' + json.dumps(rep, indent=1, ensure_ascii=False))
print('saved to', DEST2)
print('ALL STEPS OK' if ok else 'STAGE 2 STOPPED EARLY: copy the lines above and paste them in the chat; do not disconnect yet')
