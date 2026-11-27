"""Local human review queue for code candidates; decisions are append-only."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.dataset as ds
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get('SEARCHDATA_REVIEW_ROOT', 'runs/code-review-20261028'))
CANDIDATES = Path(os.environ.get('SEARCHDATA_REVIEW_CANDIDATES',
                                 'data/code-sft/spark-candidates-20261028/candidates'))
ROOT.mkdir(parents=True, exist_ok=True)
DB = ROOT / 'decisions.sqlite'
with closing(sqlite3.connect(DB)) as conn:
    conn.execute('CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, '
                 'decision TEXT NOT NULL, reason TEXT NOT NULL, reviewer TEXT NOT NULL, created_at TEXT NOT NULL)')
    conn.commit()
if CANDIDATES.suffix == '.jsonl':
    raw_rows = [json.loads(line) for line in CANDIDATES.read_text(encoding='utf-8').splitlines() if line]
    rows = [{'doc_id': f"{r['query_id']}-block-{r['code_block_index']}",
             'instruction': r['question'], 'completion': r['code'], 'source_url': r['answer_url'],
             'license_evidence': {'spdx': f"question: {r.get('question_license') or 'unknown'}; "
                                           f"answer: {r.get('answer_license') or 'unknown'}"},
             'source_record': r} for r in raw_rows]
else:
    rows = ds.dataset(CANDIDATES, format='parquet').to_table().to_pylist()
license_path = Path('runs/code-sft-license-probe-20261028/results.jsonl')
license_rows = ([json.loads(line) for line in license_path.read_text(encoding='utf-8').splitlines() if line]
                if license_path.exists() else [])
licenses = {(row['repository'], row['commit']): row for row in license_rows}
for row in rows:
    if 'source_record' in row:
        continue
    match = re.search(r'/blob/([0-9a-f]{40})/', row.get('source_url') or '')
    evidence = licenses.get((row['repository'], match.group(1))) if match else None
    row['license_evidence'] = evidence or {'spdx': None, 'approval': 'not_checked'}
items = {row['doc_id']: row for row in rows}
if len(items) != len(rows):
    raise ValueError('Duplicate candidate IDs')
app = FastAPI(title='Code Data Review', description='Local review only; not automatic license approval.')


class Decision(BaseModel):
    doc_id: str
    decision: str
    reason: str = Field(min_length=1, max_length=2000)
    reviewer: str = Field(min_length=1, max_length=100)


@app.get('/api/items')
def queue(limit: int = 20):
    if not 1 <= limit <= 100:
        raise HTTPException(400, 'limit must be 1–100')
    with closing(sqlite3.connect(DB)) as conn:
        reviewed = {row[0] for row in conn.execute('SELECT DISTINCT doc_id FROM decisions')}
    pending = [row for key, row in sorted(items.items()) if key not in reviewed]
    return {'total': len(items), 'pending': len(pending), 'items': pending[:limit]}


@app.post('/api/decision')
def save_decision(value: Decision):
    if value.doc_id not in items or value.decision not in {'accept', 'reject', 'uncertain'}:
        raise HTTPException(400, 'Unknown candidate or decision')
    with closing(sqlite3.connect(DB)) as conn:
        conn.execute('INSERT INTO decisions(doc_id,decision,reason,reviewer,created_at) VALUES(?,?,?,?,?)',
                     (value.doc_id, value.decision, value.reason, value.reviewer,
                      datetime.now(timezone.utc).isoformat()))
        conn.commit()
    return {'saved': True, 'note': 'Review is append-only; training export is not automatically approved.'}


@app.get('/', response_class=HTMLResponse)
def index():
    return HTMLResponse('''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>代码数据审核</title><style>body{font:16px sans-serif;max-width:1000px;margin:2em auto;padding:0 1em}
pre{white-space:pre-wrap;background:#f4f4f4;padding:1em}textarea{width:100%;height:5em}button{margin:.5em}</style>
<h1>代码训练数据审核</h1><p>检查任务与代码是否匹配、来源和许可；不能确定时选择“待核查”。</p>
<p id="status"></p><p>来源：<a id="source" target="_blank" rel="noopener noreferrer"></a></p>
<p id="license"></p>
<h2>任务描述</h2><pre id="instruction"></pre><h2>代码</h2><pre id="code"></pre>
<label>审核人 <input id="reviewer"></label><p>审核理由</p><textarea id="reason"></textarea>
<p><button onclick="save('accept')">通过</button><button onclick="save('reject')">拒绝</button>
<button onclick="save('uncertain')">待核查</button></p><p id="message"></p>
<script>let item; async function load(){let d=await (await fetch('/api/items?limit=1')).json();
document.getElementById('status').textContent=`待审核 ${d.pending} / ${d.total}`; item=d.items[0];
if(!item){document.getElementById('message').textContent='没有待审核数据';return;}
let a=document.getElementById('source'); a.textContent=item.source_url;
if(item.source_url.startsWith('https://github.com/') || item.source_url.startsWith('https://stackoverflow.com/')) a.href=item.source_url;
document.getElementById('license').textContent='许可线索：'+(item.license_evidence.spdx||'尚未确定')+'（仅供审核）';
document.getElementById('instruction').textContent=item.instruction;
document.getElementById('code').textContent=item.completion;}
async function save(decision){if(!item)return; let r=await fetch('/api/decision',{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify({doc_id:item.doc_id,decision,
reason:document.getElementById('reason').value,reviewer:document.getElementById('reviewer').value})});
document.getElementById('message').textContent=r.ok?'已保存': '请填写审核人和理由';
if(r.ok){document.getElementById('reason').value=''; await load();}} load();</script></html>''')
