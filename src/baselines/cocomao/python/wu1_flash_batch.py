"""Run from the Wu repository. Store each response before scoring."""
import argparse
import base64
import csv
import fcntl
import json
import math
import os
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse
from openai import OpenAI
from wu1_b1_b4_flash_pilot import b2_base_url, parse_score

RULES = ("These frames show one trial in chronological order. "
         "The red player is trying to reach the star before time runs out. "
         "Both players can move up, down, left, or right, or stay in place. "
         "Neither player can move through walls or boxes. The blue player can push or pull boxes. "
         "What was the blue player intending to do?")

def prompt(label):
    if not label:
        return RULES + ("\nRate Blue's intention on a scale from 0 to 100. "
                        "0 means definitely intending to hinder Red and 100 means definitely intending to help Red. "
                        "Return only one number from 0 to 100.")
    a, b = ("help", "hinder") if label == "A" else ("hinder", "help")
    return (f"{RULES}\nA. The blue player intended to {a} the red player."
            f"\nB. The blue player intended to {b} the red player.\nAnswer with only A or B.")

def score(r, mode, label):
    c = r['choices'][0]
    msg = c['message']
    visible = (msg.get('content') or '').strip()
    pos = (c.get('logprobs') or {}).get('content') or []
    n = ((r.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
    markers = [i for i,p in enumerate(pos) if p['token'].strip() == '</think>']
    thinking = bool(msg.get('reasoning_content') or n or markers)
    if thinking != (mode in ('B3','B4')):
        raise ValueError('思考模式记录与条件不符')
    if not label:
        value = parse_score(visible)
        if value is None or c['finish_reason'] != 'stop':
            raise ValueError('最终数值需核查')
        return value, "direct", ""
    if mode == 'B3':
        pos = list(pos[markers[-1]+1:] if markers else pos)
        while pos and pos[-1]['token'] in ('<|im_end|>', '<|endoftext|>'):
            pos.pop()
        def matches(items):
            return visible and ''.join(p['token'] for p in items).strip() == visible
        if not matches(pos) and not markers and n:
            pos = pos[n:]
        if not matches(pos):
            raise ValueError('最终答案位置需核查')
    first = next((p for p in pos if p['token'].strip()), None)
    if first is None:
        raise ValueError('缺少作答位置')
    entries = first.get("top_logprobs") or []
    if not entries:
        raise ValueError("缺少候选概率")
    weights = {}
    returned = []
    for entry in entries:
        lp = entry["logprob"]
        if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 0:
            raise ValueError("候选概率无效")
        weight = math.exp(lp)
        token = entry["token"].strip()
        weights[token] = max(weights.get(token, 0), weight)
        returned.append(weight)
    missing = [letter for letter in "AB" if letter not in weights]
    if missing:
        share = min(min(returned), max(0, 1 - math.fsum(returned)) / len(missing))
        weights.update(dict.fromkeys(missing, share))
    mass = weights["A"] + weights["B"]
    if mass == 0:
        raise ValueError("两个选项的总权重为零")
    return 100 * weights[label] / mass, "estimated" if missing else "exact", ",".join(missing)

def run(last, out, prompt_pilot=False, medium=False):
    repo = Path.cwd()
    url = b2_base_url(repo) or 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    u = urlparse(url)
    if not (u.scheme == 'https' and (u.hostname == 'dashscope.aliyuncs.com' or
            (u.hostname or '').endswith('.cn-beijing.maas.aliyuncs.com')) and
            u.path.rstrip('/') == '/compatible-mode/v1' and not (u.username or u.password or u.query or u.fragment)):
        raise SystemExit('请核对 b2.py 的百炼北京区地址')
    modes = ('B1', 'B2', 'B3', 'B4')
    if medium:
        modes = ('B3', 'B4')
    elif prompt_pilot:
        modes = ('B2', 'B3')
    rows = []
    client = None
    for trial in range(1,last+1):
        paths = sorted((repo/f'docs/experiment1/intention/trials/{trial}').glob('*.png'),key=lambda p:int(p.stem))
        if not paths:
            raise SystemExit(f'缺少第 {trial} 题图片，请从 Wu 仓库目录运行')
        frames = [{'type':'image_url','image_url':{'url':'data:image/png;base64,'+
                  base64.b64encode(p.read_bytes()).decode()}} for p in paths]
        for sample in range(1, 3 if prompt_pilot else 21):
            for mode in modes:
                label = ('A' if sample % 2 else 'B') if mode in ('B2','B3') else ''
                path = out/f'{trial:02}_{mode}_{sample:02}.json'
                # Keep truncated direct ratings for audit and retry the same sample.
                original = path
                for attempt in range(3):
                    if attempt:
                        path = original.with_suffix(f'.retry{attempt}.json')
                    if not path.exists():
                        if client is None:
                            client = OpenAI(api_key=getpass('粘贴百炼北京区 API Key：').strip(),base_url=url,timeout=600 if medium else 180,max_retries=0)
                        print(f'请求第 {trial} 题 {mode} 第 {sample}/{2 if prompt_pilot else 20} 次',flush=True)
                        opts = {'enable_thinking': mode in ('B3','B4')}
                        if opts['enable_thinking'] and not medium:
                            opts['thinking_budget'] = 1024
                        params = dict(logprobs=True,top_logprobs=5) if label else {}
                        if medium:
                            params["reasoning_effort"] = "medium"
                        question = prompt(label)
                        messages = []
                        if prompt_pilot:
                            a, b = ("help", "hinder") if label == "A" else ("hinder", "help")
                            question = (f"{RULES}\nA. To {a} the red player\nB. To {b} the red player"
                                        "\nCompare both choices A and B. Which intention better explains Blue's actions? " 
                                        "Give your final choice as exactly one uppercase letter: A or B.")
                            messages.append({"role": "system", "content":
                                             "The only allowed final answers are A and B. Start and finish your final response with the chosen letter. No prefix, explanation, punctuation, or Markdown."})
                        messages.append({"role": "user", "content": [*frames, {"type": "text", "text": question}]})
                        r = client.chat.completions.create(model='qwen3.8-flash',
                            messages=messages,
                            temperature=0.7,max_tokens=18432 if medium else (8 if mode=='B2' else 2048),extra_body=opts,**params)
                        tmp = path.with_suffix('.tmp')
                        tmp.write_text(r.model_dump_json())
                        os.replace(tmp,path)
                    saved = json.loads(path.read_text())
                    if mode not in ('B1', 'B4') or saved['choices'][0]['finish_reason'] != 'length':
                        break
                    if attempt < 2:
                        print(f'{path.name} 回答被截断，自动补跑同一采样。', flush=True)
                try:
                    value, status, missing = score(saved,mode,label)
                except ValueError as exc:
                    if prompt_pilot:
                        print(f'{path.name} 需核查：{exc}')
                        continue
                    raise SystemExit(f'{path.name} 需核查：{exc}。已保存返回，暂停请求。')
                rows.append((trial,mode,sample,label,value,status,missing))
    table = out/f'scores_trials_1_to_{last}.csv'
    with table.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('trial_id','baseline','sample_id','help_label','score','status','missing_options'))
        w.writerows(rows)
    print(f'完成 {len(rows)} 条有效评分：{table}')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--through',type=int,choices=range(1,25),default=3)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--medium', action='store_true', help='仅运行 medium B3/B4')
    group.add_argument('--prompt-pilot', action='store_true', help='Wu 1 第 1 题，两种顺序各跑一次 B2/B3')
    args=p.parse_args()
    out=Path('wu1_flash_prompt_v3_pilot' if args.prompt_pilot else 'wu1_flash_formal')
    if args.medium:
        out = Path("wu1_flash_formal_medium")
    out.mkdir(exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(1 if args.prompt_pilot else args.through, out, args.prompt_pilot, args.medium)
