"""Collect temporally bounded community questions and accepted answers with provenance."""
from __future__ import annotations

import argparse
import html as html_text
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from lxml import html

from searchdata.storage import utc_now, write_json, write_jsonl


def collect(output: Path, max_pages: int = 5):
    if not 1<=max_pages<=10:
        raise ValueError('Page budget must be 1..10')
    if output.exists():
        raise ValueError('Use a new output directory; earlier responses are retained')
    output.mkdir(parents=True)
    rows,seen=[],set()
    requests=0
    created_before=1735689600  # 2025-01-01 UTC; separate from the 2025+ questions.
    with httpx.Client(timeout=45,headers={'User-Agent':'SearchDataResearch/0.3'}) as client:
        for page in range(1,max_pages+1):
            response=client.get('https://api.stackexchange.com/2.3/search/advanced',params={
                'site':'stackoverflow','tagged':'langchain','accepted':'True','pagesize':100,
                'page':page,'order':'desc','sort':'creation','filter':'withbody',
                'fromdate':1672531200,'todate':created_before-1})
            requests+=1
            response.raise_for_status()
            payload=response.json()
            write_json(output/'raw'/f'questions-{page:02d}.json',payload)
            if payload.get('backoff'):
                raise ValueError(f'API requested backoff; responses retained after {requests} requests')
            questions=payload.get('items',[])
            if not questions:
                break
            ids=[str(q['accepted_answer_id']) for q in questions if q.get('accepted_answer_id')]
            time.sleep(1)
            reply=client.get('https://api.stackexchange.com/2.3/answers/'+';'.join(ids),params={
                'site':'stackoverflow','filter':'withbody','pagesize':100})
            requests+=1
            reply.raise_for_status()
            answer_payload=reply.json()
            write_json(output/'raw'/f'answers-{page:02d}.json',answer_payload)
            if answer_payload.get('backoff'):
                raise ValueError(f'API requested backoff; responses retained after {requests} requests')
            answers={a['answer_id']:a for a in answer_payload.get('items',[])}
            for question in questions:
                answer=answers.get(question.get('accepted_answer_id'))
                if not answer or question['question_id'] in seen:
                    continue
                # Avoid using a newer revision or answer for a purported past training snapshot.
                latest=max(question.get('last_edit_date',question['creation_date']),
                           answer.get('last_edit_date',answer['creation_date']),answer['creation_date'])
                if latest>=created_before:
                    continue
                seen.add(question['question_id'])
                qtree=html.fromstring(question['body'])
                atree=html.fromstring(answer['body'])
                links=sorted(set(atree.xpath('//a[@href]/@href')))
                rows.append({'query_id':'so-'+str(question['question_id']),
                    'title':html_text.unescape(question['title']),'question_text':qtree.text_content(),
                    'question_html':question['body'],'source_url':question['link'],
                    'question_created_at':question['creation_date'],'question_last_edit_at':question.get('last_edit_date'),
                    'question_author':question.get('owner',{}).get('display_name'),
                    'question_author_url':question.get('owner',{}).get('link'),
                    'question_license':question.get('content_license'),'tags':question['tags'],
                    'answer_id':answer['answer_id'],'answer_url':'https://stackoverflow.com/a/'+str(answer['answer_id']),
                    'answer_text':atree.text_content(),'answer_html':answer['body'],
                    'answer_created_at':answer['creation_date'],'answer_last_edit_at':answer.get('last_edit_date'),
                    'answer_author':answer.get('owner',{}).get('display_name'),
                    'answer_author_url':answer.get('owner',{}).get('link'),
                    'answer_license':answer.get('content_license'),'answer_score':answer['score'],
                    'answer_links':links,'documentation_links':[u for u in links if urlsplit(u).hostname in
                        {'docs.langchain.com','python.langchain.com','api.python.langchain.com'}],
                    'question_code_blocks':len(qtree.xpath('//pre')),'answer_code_blocks':len(atree.xpath('//pre')),
                    'label_scope':'Accepted community answer; not a proof of correctness or current-version compatibility.'})
            write_jsonl(output/'questions.jsonl',rows)
            print(f'Page {page}: {len(questions)} questions, {len(rows)} temporally eligible pairs; requests {requests}',flush=True)
            if not payload.get('has_more'):
                break
            time.sleep(1)
    report={'created_at':utc_now(),'questions':len(rows),'requests':requests,'max_pages':max_pages,
        'source':'Stack Exchange API search and accepted answers; real community data.',
        'temporal_rule':'Question creation, last edit, answer creation and last edit all before 2025-01-01 UTC.',
        'answer_links_to_langchain_docs':sum(bool(r['documentation_links']) for r in rows),
        'answer_has_code':sum(r['answer_code_blocks']>0 for r in rows),
        'license':'Retain author, question/answer URL and per-post license. Do not include raw posts in the code repository.',
        'quality':'Accepted status is weak evidence; these records have not been manually judged.'}
    write_json(output/'source.json',report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('data/questions/stackoverflow-langchain-before2025'))
    parser.add_argument('--max-pages',type=int,default=5)
    args=parser.parse_args()
    collect(args.output,args.max_pages)


if __name__=='__main__':
    main()
