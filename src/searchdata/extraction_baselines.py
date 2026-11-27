"""Compare structure preservation with general HTML-to-text/Markdown tools."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import trafilatura
from lxml import etree

from searchdata.extraction_audit import fenced_code, normalize_code
from searchdata.storage import read_jsonl, utc_now, write_json, write_jsonl


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--collection',type=Path,default=Path('data/collections/langchain-structured'))
    parser.add_argument('--references',type=Path,default=Path('runs/extraction/langchain-markdown/references'))
    parser.add_argument('--markdownify-path',type=Path,default=Path('data/baselines/markdownify-1.2.2'))
    parser.add_argument('--output',type=Path,default=Path('runs/extraction/common-baselines'))
    args=parser.parse_args()
    sys.path.insert(0,str(args.markdownify_path.resolve()))
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    docs=sorted(read_jsonl(args.collection/'corpus.jsonl'),key=lambda d:d['doc_id'])[:20]
    rows=[]
    for doc in docs:
        name=hashlib.sha256((doc['source_url']+'.md').encode()).hexdigest()+'.md'
        ref=args.references/name
        if not ref.exists():
            continue
        codes=[normalize_code(x) for x in fenced_code(ref.read_text(encoding='utf-8'))]
        raw=Path(doc['raw_file']).read_bytes()
        html=raw.decode('utf-8',errors='replace')
        xml=trafilatura.extract(raw,include_comments=False,include_tables=True,include_formatting=True,output_format='xml')
        decoded=''.join(etree.fromstring(xml.encode()).itertext()) if xml else ''
        md=trafilatura.extract(raw,include_comments=False,include_tables=True,include_formatting=True,output_format='markdown') or ''
        soup=BeautifulSoup(html,'html.parser')
        main=soup.find(id='content-area') or soup.find('main') or soup.find('article') or soup
        candidates={'structured':doc['text'],'trafilatura_xml':decoded,'trafilatura_markdown':md,
                    'markdownify_full_html':markdownify(html),
                    'markdownify_main_element':markdownify(str(main))}
        normalized={name:normalize_code(text) for name,text in candidates.items()}
        rows.append({'doc_id':doc['doc_id'],'source_url':doc['source_url'],'reference_blocks':len(codes),
            'preserved':{name:sum(code in text for code in codes) for name,text in normalized.items()},
            'output_characters':{name:len(text) for name,text in normalized.items()}})
    methods=list(rows[0]['preserved'])
    counts={m:sum(r['preserved'][m] for r in rows) for m in methods}
    total=sum(r['reference_blocks'] for r in rows)
    rng=np.random.default_rng(42)
    selected=rng.integers(0,len(rows),(20000,len(rows)))
    denominators=np.asarray([r['reference_blocks'] for r in rows])[selected].sum(1)
    intervals={}
    for method in methods:
        if method=='structured':
            continue
        delta=np.asarray([r['preserved']['structured']-r['preserved'][method] for r in rows])
        values=delta[selected].sum(1)/np.maximum(denominators,1)
        intervals[method]=np.quantile(values,[.025,.975]).tolist()
    summary={'created_at':utc_now(),'pages':len(rows),'reference_blocks':total,'counts':counts,
        'rates':{m:counts[m]/total for m in methods},'structured_minus_baseline_95ci_by_page':intervals,
        'versions':{n:importlib.metadata.version(n) for n in ['markdownify','beautifulsoup4','soupsieve','trafilatura']},
        'input_policy':'Same captured HTML and same authored .md references; first 20 stable IDs, 19 available references.',
        'matching':'Verbatim code after normalizing line endings and trailing whitespace; no execution or human semantic judgments.',
        'caveats':['Reference Markdown is a convenient source when available, so extracting that same reference gives 301/301 by definition, not an independent baseline.',
                   'Full HTML Markdown may retain navigation or other unrelated content; character count is not a precision score.',
                   '19 nonrandom pages and snippets within a page are not independent.']}
    write_jsonl(args.output/'per_page.jsonl',rows)
    write_json(args.output/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
