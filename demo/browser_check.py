import os
from playwright.sync_api import sync_playwright
from pathlib import Path
from vbd.config import ROOT
with sync_playwright() as pw:
    browser=pw.chromium.launch(args=['--no-sandbox'])
    p=browser.new_page(viewport={'width':1100,'height':940})
    p.goto('http://127.0.0.1:8065/#'+os.environ['DEMO_TOKEN'])
    def click(i):
        p.click('#'+i)
        p.wait_for_function("!document.querySelector('#check').disabled")
        v=p.inner_text('#verdict')
        print(i,v,flush=True)
        assert 'اتصال' not in v
    click('enrol')
    assert 'موفق' in p.inner_text('#verdict')
    click('inspect')
    assert '796' in p.inner_text('#rows')
    for c in ['test0','test3','other','replay','vc_knn','tts_mms_knn']:
        p.select_option('#kind',c)
        click('check')
        assert 'آستانه' in p.inner_text('#info')
        if c in ['test0','vc_knn']:
            p.screenshot(path=str(Path(ROOT)/f'results/figures/s9_{c}.png'),full_page=True)
    p.set_viewport_size({'width':390,'height':850})
    assert p.evaluate('document.documentElement.scrollWidth<=390')
    browser.close()
    print('Browser PASS')
