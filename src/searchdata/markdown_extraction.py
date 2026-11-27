"""Adapt Markdownify and markdown-it-py output to SearchData document blocks."""
from __future__ import annotations

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from markdownify import markdownify

PARSER_VERSION = 'markdownify-markdown-it-v1'


def extract_markdown_document(page: str, url: str, declared_version: str | None = None) -> dict:
    soup = BeautifulSoup(page, 'html.parser')
    content = (soup.find(id='content-area') or soup.find('main') or soup.find('article')
               or soup.select_one('[role="main"]') or soup)
    for element in content.select('script,style,nav,aside,button,noscript'):
        element.decompose()
    # Sphinx puts API names in <dt> and descriptions in <dd>. Markdownify's
    # default indents dd contents as code; use native HTML headings/divisions
    # before handing conversion and Markdown parsing to the libraries.
    for element in content.select('dt,dd'):
        element.name = 'h5' if element.name == 'dt' and element.get('id') else 'div'
    markdown = markdownify(str(content), heading_style='ATX', bullets='-')
    tokens = MarkdownIt().parse(markdown)
    lines = markdown.splitlines()
    blocks, headings = [], []
    for index, token in enumerate(tokens):
        if token.map is None or token.type not in {'heading_open', 'paragraph_open', 'fence', 'code_block'}:
            continue
        start, end = token.map
        text = '\n'.join(lines[start:end]).strip('\n')
        if not text.strip():
            continue
        kind = 'code' if token.type in {'fence', 'code_block'} else 'text'
        if token.type == 'heading_open':
            kind = 'heading'
            level = int(token.tag[1])
            inline = tokens[index + 1] if index + 1 < len(tokens) else None
            heading = inline.content if inline and inline.type == 'inline' else text
            headings = [(old_level, value) for old_level, value in headings if old_level < level]
            headings.append((level, heading))
        blocks.append({'block_id': f'b{len(blocks)}', 'kind': kind, 'text': text,
                       'heading_path': [value for _, value in headings], 'anchor': None,
                       'language': token.info.strip() or None if kind == 'code' else None})
    if not blocks:
        raise ValueError('Markdownify returned no parseable blocks')
    title_element = soup.find('h1') or soup.find('title')
    title = title_element.get_text(' ', strip=True) if title_element else url
    return {'doc_id': url, 'source_url': url, 'title': title,
            'text': '\n\n'.join(block['text'] for block in blocks), 'blocks': blocks,
            'parser_version': PARSER_VERSION, 'source_version': declared_version,
            'version_origin': 'collection_config' if declared_version else 'unknown',
            'code_blocks': sum(b['kind'] == 'code' for b in blocks), 'table_blocks': 0}
