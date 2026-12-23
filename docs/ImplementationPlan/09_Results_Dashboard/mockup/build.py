"""Joins page.css, page.js and data.json (made by extract.py) into mockup.html. Reference only.

FONT is inter-latin-wght-normal.woff2 from the npm package @fontsource-variable/inter (OFL-1.1)."""
import base64, sys
r=lambda p:open(p,encoding='utf8').read()
font='data:font/woff2;base64,'+base64.b64encode(open(sys.argv[1],'rb').read()).decode()
data=r('data.json').replace('</','<\\/')
open('mockup.html','w',encoding='utf8').write(f'''<!DOCTYPE html>
<html lang="en" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InfiniTune results: design mock-up</title><style>{r('page.css').replace('__FONT__',font)}</style></head>
<body><header><div class="wrap"><a class="brand" href="#/overview">InfiniTune results</a><nav aria-label="Main"><a data-p="overview">Overview</a><a data-p="tasks">Tests</a><a data-p="roadmap">Next tests</a></nav>
<div class="seg" role="group" aria-label="Level of detail"><button data-mode="quick">Quick</button><button data-mode="advanced">Advanced</button></div><button class="icon" id="theme" aria-label="Switch light or dark"><svg viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="7" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M9 2a7 7 0 0 1 0 14z" fill="currentColor"/></svg></button></div></header>
<main><div class="wrap"></div></main><footer><div class="wrap small">Design mock-up on real result files. Not the finished dashboard.</div></footer>
<script type="application/json" id="data">{data}</script><script>{r('page.js')}</script></body></html>''')
