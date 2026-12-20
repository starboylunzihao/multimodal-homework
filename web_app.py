"""NumPy CLIP 图文检索 Web 演示。

复用本项目已经完成的 image_encoder.py / text_encoder.py / clip.py，
只额外提供 FastAPI + Uvicorn 的网页入口，效果对应课程视频中的界面。
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import html
import json
import re
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from clip import CLIP

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / 'templates' / 'index.html'
CASES = ROOT / 'demo_data' / 'cases.json'
CACHE = ROOT / 'web_gallery_cache.npz'

app = FastAPI(title='NumPy CLIP 图文检索')
app.mount('/demo_data', StaticFiles(directory=ROOT / 'demo_data'), name='demo_data')

_server = None


def _cache_signature():
    parts = []
    for path in (ROOT / 'openclip.npz', CASES):
        stat = path.stat()
        parts.append(f'{path.name}:{stat.st_size}:{int(stat.st_mtime)}')
    return '|'.join(parts)


class Gallery:
    """一次性加载模型并缓存图库图文特征。"""

    def __init__(self):
        self.model = CLIP()
        with CASES.open(encoding='utf-8') as f:
            self.rows = json.load(f)['gallery']
        sig = _cache_signature()
        if CACHE.exists():
            try:
                with np.load(CACHE, allow_pickle=False) as data:
                    if str(data['signature']) == sig:
                        self.images = data['images']
                        self.texts = data['texts']
                        return
            except Exception:
                pass
        self.images = np.concatenate([
            self.model.encode_image(ROOT / 'demo_data' / row['image'])
            for row in self.rows
        ]).astype(np.float32)
        self.texts = self.model.encode_text([row['text'] for row in self.rows]).astype(np.float32)
        np.savez(CACHE, signature=np.array(sig), images=self.images, texts=self.texts)

    def search(self, mode, query, top_k):
        started = time.perf_counter()
        if mode == 'text':
            vector = self.model.encode_text(query)
            scores = self.model.similarity(self.images, vector)[:, 0]
        else:
            vector = self.model.encode_image(query)
            scores = self.model.similarity(vector, self.texts)[0]
        order = self.model.rank(scores)[:top_k]
        results = []
        for rank, index in enumerate(order, 1):
            i = int(index)
            row = self.rows[i]
            image_url = '/demo_data/' + quote(row['image'])
            results.append({
                'rank': rank,
                'score': float(scores[i]),
                'image_url': image_url,
                'caption': row['caption'],
                'headline': row['headline'],
                'file_name': Path(row['image']).name,
                'source_url': row.get('url', ''),
            })
        return results, time.perf_counter() - started


gallery = Gallery()


def _options(top_k):
    return ''.join(
        f'<option value="{n}"{" selected" if n == top_k else ""}>{n}</option>'
        for n in (1, 3, 5, 10)
    )


def _result_html(results):
    if not results:
        return '''
        <div class="empty">
          <h2>查询结果将在这里显示</h2>
          <p>选择一种输入方式，点击“开始检索”。</p>
        </div>'''
    cards = []
    for item in results:
        caption = html.escape(item['caption'])
        headline = html.escape(item['headline'])
        cards.append(f'''
        <article class="card">
          <a href="{html.escape(item['image_url'], quote=True)}" target="_blank" rel="noopener">
            <img src="{html.escape(item['image_url'], quote=True)}" alt="{caption}">
          </a>
          <div class="card-body">
            <div class="card-meta"><span>#{item['rank']}</span><span>余弦相似度 {item['score']:.4f}</span></div>
            <div class="bar"><i style="width:{max(0, min(100, item['score'] * 100)):.1f}%"></i></div>
            <p class="caption">{caption}</p>
            <p class="headline">{headline}</p>
            <p class="file">{html.escape(item['file_name'])} · Attribution-NonCommercial ShareAlike License</p>
          </div>
        </article>''')
    return '<div class="cards">' + ''.join(cards) + '</div>'


def render_page(mode='text', text='', top_k=5, results=None, query_label='', elapsed=0.0, error=''):
    results = results or []
    if len(gallery.rows) >= 20000:
        badge = '教师模式：20,000 张图片 · 100,000 条 caption'
    else:
        badge = f'演示模式：{len(gallery.rows)} 张图片 · {len(gallery.rows)} 条 caption'
    error_html = f'<div class="error">{html.escape(error)}</div>' if error else ''
    summary = ''
    if query_label:
        summary = (
            f'<div class="summary">{html.escape(query_label)} · {elapsed:.2f} 秒 · '
            f'候选库 {len(gallery.rows)} 张图片 / {len(gallery.rows)} 条 caption</div>'
        )
    template = TEMPLATE.read_text(encoding='utf-8')
    replacements = {
        '{{BADGE}}': badge,
        '{{MODE}}': mode,
        '{{TEXT_ACTIVE}}': 'active' if mode == 'text' else '',
        '{{IMAGE_ACTIVE}}': 'active' if mode == 'image' else '',
        '{{TEXT_VALUE}}': html.escape(text, quote=True),
        '{{TOPK_OPTIONS}}': _options(top_k),
        '{{SUMMARY}}': summary,
        '{{RESULTS}}': _result_html(results),
        '{{ERROR}}': error_html,
    }
    # 一次性替换：只扫描原模板一遍，替换进去的内容不会被再次扫描。
    # 避免用户输入（如 {{RESULTS}}）或 caption 中的占位符被二次解释。
    def repl(match):
        return replacements.get(match.group(0), match.group(0))
    return re.sub(r'\{\{[A-Z_]+\}\}', repl, template)


@app.get('/', response_class=HTMLResponse)
def index():
    return render_page()


@app.post('/search', response_class=HTMLResponse)
async def search(request: Request):
    form = await request.form()
    mode = form.get('mode', 'text')
    if mode not in ('text', 'image'):
        mode = 'text'
    try:
        top_k = int(form.get('top_k', 5))
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(1, min(10, top_k))

    text = str(form.get('text', '') or '').strip()
    error = ''
    results = []
    query_label = ''
    elapsed = 0.0

    if mode == 'text':
        if not text:
            error = '请输入英文描述或问题。'
        else:
            query_label = f'文字查询：{text}'
            try:
                results, elapsed = gallery.search('text', text, top_k)
            except Exception as exc:
                error = f'检索失败：{exc}'
    else:
        upload = form.get('image')
        if not hasattr(upload, 'read') or not getattr(upload, 'filename', None):
            error = '请选择要上传的图片。'
        else:
            data = await upload.read()
            if not data:
                error = '上传的文件为空。'
            elif len(data) > 8 * 1024 * 1024:
                error = '图片不能超过 8 MB。'
            else:
                suffix = Path(upload.filename).suffix or '.png'
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(data)
                    tmp_path = Path(tmp.name)
                try:
                    query_label = f'图片查询：{upload.filename}'
                    results, elapsed = gallery.search('image', tmp_path, top_k)
                except Exception as exc:
                    error = f'图片无法识别，请更换图片：{exc}'
                finally:
                    tmp_path.unlink(missing_ok=True)

    return render_page(mode, text, top_k, results, query_label, elapsed, error)


@app.post('/stop')
async def stop():
    def do_stop():
        if _server is not None:
            _server.should_exit = True
        else:
            os.kill(os.getpid(), signal.SIGINT)
    threading.Timer(0.2, do_stop).start()
    return HTMLResponse('<p style="font-family:sans-serif;padding:24px">服务已停止，可以关闭此页面。</p>')


def _open_browser_when_ready():
    """等服务真正监听端口后再打开浏览器，避免打开时还没就绪。"""
    import socket
    import webbrowser
    for _ in range(60):
        try:
            with socket.create_connection(('127.0.0.1', 8765), timeout=0.5):
                webbrowser.open('http://127.0.0.1:8765')
                return
        except OSError:
            time.sleep(0.5)


def main():
    global _server
    config = uvicorn.Config(app, host='127.0.0.1', port=8765, log_level='info')
    _server = uvicorn.Server(config)
    print('Open http://127.0.0.1:8765')
    if '--no-browser' not in sys.argv:
        threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    _server.run()


if __name__ == '__main__':
    main()
